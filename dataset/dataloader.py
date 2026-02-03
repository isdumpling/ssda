import os.path
import pandas as pd
import torch
import torchaudio
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import math
import torch.nn.functional as F

TARGET_LENGTH = 96
N_MELS = 64
LOG_EPS = math.log(1e-9)

class AudioLongTailDataset(Dataset):
    def __init__(self, data_frame, data_dir, transform, target_length=TARGET_LENGTH, n_mels=N_MELS, mode='train', domain='source'):
        self.data_frame = data_frame
        self.data_dir = data_dir
        self.transform = transform
        self.target_length = target_length
        self.n_mels = n_mels
        self.mode = mode
        self.domain = domain
        self.targets = data_frame['label'].tolist()
        self.img_num_list = [0] * len(data_frame['label'].unique())
        for label in self.targets:
            self.img_num_list[label] += 1

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        audio_path = os.path.join(self.data_dir, self.data_frame.iloc[idx, 0])
        label = self.data_frame.iloc[idx, 1]

        waveform, sample_rate = torchaudio.load(audio_path)

        resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)
        waveform = resampler(waveform)

        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        mel_spectrogram_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=16000,
            n_fft=400,
            win_length=400,
            hop_length=160,
            n_mels=self.n_mels,
            f_min=125,
            f_max=7500
        )

        mel_spectrogram = mel_spectrogram_transform(waveform)
        log_mel_spectrogram = torch.log(mel_spectrogram + 1e-9)

        # 裁剪或填充 mel spectrogram，并记录 start 位置用于 waveform 对齐
        T = log_mel_spectrogram.shape[2]
        start = 0  # 默认从头开始
        
        if T > self.target_length:
            if self.mode == 'train':
                # 训练：随机裁剪
                start = torch.randint(0, T - self.target_length + 1, (1,)).item()
            else:
                # 测试：居中裁剪
                start = (T - self.target_length) // 2
            log_mel_spectrogram = log_mel_spectrogram[:, :, start:start+self.target_length]
        else:
            # 如果音频太短，进行填充
            padding = self.target_length - log_mel_spectrogram.shape[2]
            log_mel_spectrogram = F.pad(log_mel_spectrogram, (0, padding), value=LOG_EPS)

        if self.transform:
            log_mel_spectrogram = self.transform(log_mel_spectrogram)

        if self.domain == 'target':
            # 对 waveform 使用相同的 start 位置，确保与 mel 对齐
            # hop_length=160，所以 waveform 的 start 位置需要乘以 160
            target_waveform_length = self.target_length * 160
            waveform_start = start * 160
            
            # 检查 waveform 是否足够长并裁剪/填充
            if waveform.shape[1] >= waveform_start + target_waveform_length:
                waveform = waveform[:, waveform_start:waveform_start+target_waveform_length]
            elif waveform.shape[1] > waveform_start:
                # waveform 比 start 长但不够目标长度，需要裁剪后填充
                cropped_wave = waveform[:, waveform_start:]
                padding = target_waveform_length - cropped_wave.shape[1]
                waveform = torch.nn.functional.pad(cropped_wave, (0, padding))
            else:
                # waveform 太短，直接填充到目标长度
                padding = target_waveform_length - waveform.shape[1]
                waveform = torch.nn.functional.pad(waveform, (0, padding))

            # 在返回前创建连续内存副本，解决 DataLoader collate 问题
            # 使用 +0 技巧强制创建新张量
            mel_out = log_mel_spectrogram + 0.0
            wave_out = waveform + 0.0
            return mel_out, label, idx, wave_out

        # 对于 source domain 也创建连续副本
        mel_out = log_mel_spectrogram + 0.0
        return mel_out, label, idx

def _load_domain_data(domain_dir, class_to_idx):
    print("-" * 50)
    print(f"Scanning directory : {domain_dir}")
    if not os.path.isdir(domain_dir):
        print(f"Warning! There is no directory: {domain_dir}")
    file_paths, labels = [], []
    for class_name in class_to_idx.keys():
        class_dir = os.path.join(domain_dir, class_name)
        for file_name in sorted(os.listdir(class_dir)):
            if file_name.endswith(('.wav')):
                file_paths.append(os.path.join(os.path.basename(domain_dir), class_name, file_name))
                labels.append(class_to_idx[class_name])
    return pd.DataFrame({"file_path": file_paths, "label": labels})

def get_cross_domain_audio_dataset(root, args):
    source_dir = os.path.join(root, args.source_domain)
    target_dir = os.path.join(root, args.target_domain)

    class_to_idx = {'cough': 0, 'non-cough': 1}

    source_df = _load_domain_data(source_dir, class_to_idx)
    target_df = _load_domain_data(target_dir, class_to_idx)

    seed = int(args.seed)

    source_train_df, source_test_df = train_test_split(source_df, test_size=0.2, random_state=seed, stratify=source_df['label'])

    target_train_df, target_test_df = train_test_split(target_df, test_size=0.2, random_state=seed, stratify=target_df['label'])

    source_train_dataset = AudioLongTailDataset(source_train_df, root, transform=None, mode='train', domain='source')
    source_test_dataset = AudioLongTailDataset(source_test_df, root, transform=None, mode='test', domain='source')
    target_train_dataset = AudioLongTailDataset(target_train_df, root, transform=None, mode='train', domain='target')
    target_test_dataset = AudioLongTailDataset(target_test_df, root, transform=None, mode='test', domain='target')

    print(f"Source Domain: Train={len(source_train_dataset)}, Test={len(source_test_dataset)}")
    print(f"Target Domain: Train(unlabeled)={len(target_train_dataset)}, Test={len(target_test_dataset)}")
    print(f"Source Train Class Counts: {source_train_dataset.img_num_list}")

    return source_train_dataset, source_test_dataset, target_train_dataset, target_test_dataset
