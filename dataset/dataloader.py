import os.path
import pandas as pd
import torch
import torchaudio
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

TARGET_LENGTH = 96
N_MELS = 64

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

        if log_mel_spectrogram.shape[2] > self.target_length:
            log_mel_spectrogram = log_mel_spectrogram[:, :, :self.target_length]
        else:
            padding = self.target_length - log_mel_spectrogram.shape[2]
            log_mel_spectrogram = torch.nn.functional.pad(log_mel_spectrogram, (0, padding))

        if self.transform:
            log_mel_spectrogram = self.transform(log_mel_spectrogram)

        if self.domain == 'target':
            target_waveform_length = self.target_length * 160
            if waveform.shape[1] > target_waveform_length:
                waveform = waveform[:, :target_waveform_length]
            else:
                padding = target_waveform_length - waveform.shape[1]
                waveform = torch.nn.functional.pad(waveform, (0, padding))

            return log_mel_spectrogram, label, idx, waveform

        return log_mel_spectrogram, label, idx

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
