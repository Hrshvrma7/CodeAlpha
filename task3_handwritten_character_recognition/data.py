import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# EMNIST images are stored transposed relative to how humans read them.
# This transform fixes the orientation so digits/letters look upright.
# EMNIST images are stored transposed relative to how humans read them.
# This transform fixes the orientation so digits/letters look upright.
class EMNISTOrientationFix:
    """Picklable replacement for the old lambda-based fix (lambdas can't be
    pickled by Windows' multiprocessing, which DataLoader workers need)."""
    def __call__(self, img):
        img = transforms.functional.rotate(img, -90)
        img = transforms.functional.hflip(img)
        return img


_EMNIST_FIX = EMNISTOrientationFix()

NORMALIZE_MEAN = (0.1307,)
NORMALIZE_STD = (0.3081,)


def _base_transform(augment: bool, emnist: bool):
    ops = []
    if emnist:
        ops.append(_EMNIST_FIX)
    if augment:
        ops += [
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        ]
    ops += [
        transforms.ToTensor(),
        transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ]
    return transforms.Compose(ops)


def get_datasets(dataset: str = "mnist", emnist_split: str = "balanced", data_dir: str = "./data"):
    """
    Returns (train_dataset, test_dataset, num_classes, class_names)
    """
    dataset = dataset.lower()

    if dataset == "mnist":
        train_tf = _base_transform(augment=True, emnist=False)
        test_tf = _base_transform(augment=False, emnist=False)
        train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=train_tf)
        test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=test_tf)
        class_names = [str(i) for i in range(10)]
        return train_ds, test_ds, 10, class_names

    elif dataset == "emnist":
        train_tf = _base_transform(augment=True, emnist=True)
        test_tf = _base_transform(augment=False, emnist=True)
        train_ds = datasets.EMNIST(data_dir, split=emnist_split, train=True,
                                    download=True, transform=train_tf)
        test_ds = datasets.EMNIST(data_dir, split=emnist_split, train=False,
                                   download=True, transform=test_tf)
        num_classes = len(train_ds.classes)
        class_names = list(train_ds.classes)
        return train_ds, test_ds, num_classes, class_names

    else:
        raise ValueError(f"Unknown dataset '{dataset}'. Use 'mnist' or 'emnist'.")


def get_dataloaders(dataset: str = "mnist", emnist_split: str = "balanced",
                     batch_size: int = 128, data_dir: str = "./data", num_workers: int = 2):
    train_ds, test_ds, num_classes, class_names = get_datasets(dataset, emnist_split, data_dir)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=torch.cuda.is_available())

    return train_loader, test_loader, num_classes, class_names
