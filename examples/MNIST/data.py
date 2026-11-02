import os
import torch
import random
from collections import defaultdict
from torch.utils.data import Dataset
from torchvision.datasets import MNIST
import torchvision.transforms as transforms


def generate_mnist_sequences(
    num_sequences,
    only_test=True,
    random_seed=42,
    fixed_sequence_length=None,
):
    """If ``fixed_sequence_length`` is set (int >= 3), every sequence has exactly that length."""

    random.seed(random_seed)
    label2id = defaultdict(list)
    dataset = MNIST(
        os.path.expanduser("~/.cache/mnist"),
        train=not only_test,
        download=True,
    )

    for i, (_, label) in enumerate(dataset):  # type: ignore (type checkers don't work in this language)
        label2id[label].append(i)

    num_positive = num_sequences // 2
    num_negative = num_sequences - num_positive
    max_sequence_length = 10
    positive_sequences = []
    negative_sequences = []

    even_larger_than_6, odd_smaller_than_6, smaller_than_3 = [8], [1, 3, 5], [0, 1, 2]

    while len(positive_sequences) < num_positive:
        sequence_length = (
            fixed_sequence_length
            if fixed_sequence_length is not None
            else random.randint(3, max_sequence_length)
        )
        transition_1_index = random.randint(0, sequence_length - 3)
        transition_2_index = random.randint(transition_1_index + 1, sequence_length - 2)
        transition_3_index = random.randint(transition_2_index + 1, sequence_length - 1)

        digit_1, digit_2, digit_3 = (
            random.choice(even_larger_than_6),
            random.choice(odd_smaller_than_6),
            random.choice(smaller_than_3),
        )

        sequence = (
            random.choices(
                list(set(range(10)) - set(even_larger_than_6)), k=transition_1_index
            )
            + [digit_1]
            + random.choices(
                list(set(range(10)) - set(odd_smaller_than_6)),
                k=transition_2_index - transition_1_index - 1,
            )
            + [digit_2]
            + random.choices(
                list(set(range(10)) - set(smaller_than_3)),
                k=transition_3_index - transition_2_index - 1,
            )
            + [digit_3]
            + random.choices(
                list(set(range(10))),
                k=sequence_length - transition_3_index - 1,
            )
        )

        positive_sequences.append(sequence)

    # There must be a better way to do this than random sampling but don't know
    while len(negative_sequences) < num_negative:
        sequence_length = (
            fixed_sequence_length
            if fixed_sequence_length is not None
            else random.randint(3, max_sequence_length)
        )
        candidate = [random.choice(range(10)) for _ in range(sequence_length)]

        found_first = -1
        for i in range(sequence_length):
            if candidate[i] in even_larger_than_6:
                found_first = i
                break

        if found_first == -1:
            negative_sequences.append(candidate)
            continue

        found_second = -1
        for i in range(found_first + 1, sequence_length):
            if candidate[i] in odd_smaller_than_6:
                found_second = i
                break

        if found_second == -1:
            negative_sequences.append(candidate)
            continue

        found_third = -1
        for i in range(found_second + 1, sequence_length):
            if candidate[i] in smaller_than_3:
                found_third = i
                break

        if found_third == -1:
            negative_sequences.append(candidate)

    sequences, idx_sequences, labels, simple_events = [], [], [], []

    for sequence in positive_sequences:
        image_seq = []
        idx_seq = []
        simple_event_seq = []
        for number in sequence:
            choice_idx = random.choice(label2id[number])
            idx_seq.append(choice_idx)
            image_seq.append(dataset[choice_idx][0])
            simple_event_seq.append(
                [
                    number < 3,
                    3 <= number <= 6,
                    number > 6,
                    number % 2 == 0,
                    number % 2 != 0,
                ]
            )
        sequences.append(image_seq)
        idx_sequences.append(idx_seq)
        simple_events.append(simple_event_seq)
        labels.append(1)

    for sequence in negative_sequences:
        image_seq = []
        idx_seq = []
        simple_event_seq = []
        for number in sequence:
            choice_idx = random.choice(label2id[number])
            idx_seq.append(choice_idx)
            image_seq.append(dataset[choice_idx][0])
            simple_event_seq.append(
                [
                    number < 3,
                    3 <= number <= 6,
                    number > 6,
                    number % 2 == 0,
                    number % 2 != 0,
                ]
            )
        sequences.append(image_seq)
        idx_sequences.append(idx_seq)
        simple_events.append(simple_event_seq)
        labels.append(0)

    return (
        sequences,
        idx_sequences,
        labels,
        simple_events,
    )


class MNISTSimpleEvents(Dataset):
    def __init__(self, train=True):

        self.dataset = MNIST(
            os.path.expanduser("~/.cache/mnist"),
            train=train,
            download=True,
        )

        self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]

        # we have 3 labels for the magnitude of the number: x<3 / 3<x<6 / x>6
        # and 2 labels for the parity of the number: even / odd
        custom_labels = [
            label < 3,
            3 <= label <= 6,
            label > 6,
            label % 2 == 0,
            label % 2 != 0,
        ]

        return (
            self.transform(img).float(),
            torch.tensor(list(map(float, custom_labels))),
        )


# -----------------------------------------------------------------------------
# System loader (YAML-driven verification)
# -----------------------------------------------------------------------------

def load_mnist_system_data(config: dict, args) -> "DataBundle":
    from torch.nn.utils.rnn import pad_sequence
    from src.utils import resolve_num_sequences
    from src.verification.system import DataBundle

    num_sequences = resolve_num_sequences(args, config, default=2000)
    random_seed = int(config.get("seed", getattr(args, "seed", 123)))
    only_test = bool(config.get("only_test", True))

    dataset = MNISTSimpleEvents(train=not only_test)
    fixed_len = config.get("fixed_sequence_length")
    (_, idx_sequences, raw_labels, _) = generate_mnist_sequences(
        num_sequences=num_sequences,
        only_test=only_test,
        random_seed=random_seed,
        fixed_sequence_length=fixed_len,
    )

    image_sequences = [torch.stack([dataset[i][0] for i in seq]) for seq in idx_sequences]
    padded_sequences = pad_sequence(image_sequences, batch_first=True, padding_value=0.0).float()
    seq_lengths = torch.tensor([len(seq) for seq in image_sequences])
    mask = (torch.arange(padded_sequences.size(1))[None, :] < seq_lengths[:, None]).float()
    labels_tensor = torch.tensor(raw_labels)

    original_indices = list(range(len(raw_labels)))

    return DataBundle(
        sequences=padded_sequences,
        mask=mask,
        labels=labels_tensor,
        original_indices=original_indices,
    )
