import time

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# Dataset Forming function
class DefinedDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()  # windows -> float32 tensor
        self.y = torch.from_numpy(
            y
        ).long()  # labels -> int64 (required by CrossEntropyLoss)
        if self.X.ndim == 2:  # single-channel: (N, windowSize) -> (N, 1, windowSize)
            self.X = self.X.unsqueeze(1)
        # multi-channel (channel="all"): already (N, channels, windowSize) -- no change needed

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ======================================================================
# Training
# ======================================================================
def train_one_epoch(model, loader, criterion, optimizer, device, pbar):
    """Train the model for one epoch. Return (accuracy %, mean loss)."""
    model.train()
    total, correct, runningLoss = 0, 0, 0.0

    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        batchSize = labels.size(0)
        total += batchSize
        runningLoss += loss.item() * batchSize
        correct += (outputs.argmax(dim=1) == labels).sum().item()

        pbar.set_postfix(
            phase="Train",
            loss=f"{runningLoss / total:.4f}",
            acc=f"{100 * correct / total:.2f}%",
        )
        pbar.update(1)

    return 100 * correct / total, runningLoss / total


def validate_one_epoch(model, loader, criterion, device, pbar, train_acc, train_loss):
    """Evaluate the model on the validation set. Return (accuracy %, mean loss)."""
    model.eval()
    total, correct, runningLoss = 0, 0, 0.0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            batchSize = labels.size(0)
            total += batchSize
            runningLoss += loss.item() * batchSize
            correct += (outputs.argmax(dim=1) == labels).sum().item()

            pbar.set_postfix(
                tr_acc=f"{train_acc:.2f}%",
                tr_loss=f"{train_loss:.4f}",
                val_acc=f"{100 * correct / total:.2f}%",
                val_loss=f"{runningLoss / total:.4f}",
            )
            pbar.update(1)

    return 100 * correct / total, runningLoss / total


def train_model(model, train_loader, val_loader, criterion, optimizer,
                early_stopping, num_epochs, device):
    """
    Train the model with validation and early stopping.

    Returns
    -------
    dict with:
        train_acc, val_acc, train_loss, val_loss : lists, one value per epoch
        epochs : number of epochs that ran
        time   : training time in seconds
    """
    history = {"train_acc": [], "val_acc": [], "train_loss": [], "val_loss": []}
    early_stopping.reset()
    epochsRun = 0

    timeInit = time.perf_counter()
    for epoch in range(num_epochs):
        epochsRun = epoch + 1
        with tqdm(
            total=len(train_loader) + len(val_loader),
            desc=f"Epoch [{epochsRun}/{num_epochs}]",
            dynamic_ncols=True,
        ) as pbar:
            train_acc, train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, device, pbar
            )
            val_acc, val_loss = validate_one_epoch(
                model, val_loader, criterion, device, pbar, train_acc, train_loss
            )

        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        early_stopping.check_early_stop(
            val_acc=val_acc, train_loss=train_loss, val_loss=val_loss
        )
        if early_stopping.stop_training:
            print(f"Early stopping at epoch {epochsRun}")
            break

    timeTrain = time.perf_counter() - timeInit
    print(f"Training Time: {timeTrain:.4f} seconds")

    history["epochs"] = epochsRun
    history["time"] = timeTrain
    return history


# ======================================================================
# Testing
# ======================================================================
def test_model(model, test_ds, device, batch_size=256):
    """
    Test the model on the full test set in batches.
    Same steps as the old testing block.
    batch_size can usually be 2x the training batch size (no gradients).

    Returns
    -------
    y_true         : numpy array of true labels
    y_pred_classes : numpy array of predicted labels
    testTime       : test time in seconds
    """
    model.eval()
    X_test = test_ds.X
    preds = []

    testTime_Init = time.perf_counter()
    with torch.inference_mode():
        for iterTest in range(0, len(X_test), batch_size):
            inputs = X_test[iterTest:iterTest + batch_size].to(device, non_blocking=True)
            outputs = model(inputs)
            preds.append(outputs.argmax(dim=1).cpu())
    y_pred = torch.cat(preds)  # full test set
    testTime_End = time.perf_counter()
    testTime = testTime_End - testTime_Init
    print(f"Testing Time: {testTime:.4f} seconds")

    y_pred_classes = y_pred.cpu().numpy()
    y_true = test_ds.y.cpu().numpy()
    return y_true, y_pred_classes, testTime


# ======================================================================
# Plots
# ======================================================================
def plot_history(hist):
    """Return a figure with the accuracy and loss curves from train_model()."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    ax1.plot(hist["train_acc"], label="Train Accuracy")
    ax1.plot(hist["val_acc"], label="Validation Accuracy")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.set_title("Training and Validation Accuracy")

    ax2.plot(hist["train_loss"], label="Train Loss")
    ax2.plot(hist["val_loss"], label="Validation Loss")
    ax2.set_xlabel("Epochs")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.set_title("Training and Validation Loss")

    return fig


def plot_confusion_matrix(y_true, y_pred, labelsPlot):
    """Return a confusion matrix figure with one row and one column per class."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labelsPlot))))
    fig, ax = plt.subplots(figsize=(7, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labelsPlot)
    disp.plot(cmap="Blues", colorbar=False, ax=ax, values_format="d")

    # Larger fonts for the larger canvas
    ax.tick_params(labelsize=12)
    ax.set_xlabel("Predicted label", fontsize=14)
    ax.set_ylabel("True label", fontsize=14)
    for t in disp.text_.ravel():
        t.set_fontsize(12)

    fig.tight_layout()
    return fig


def plot_results(hist, y_true, y_pred, labelsPlot, show=True):
    """
    Make the training-curve figure and the confusion matrix figure.
    Show them if show=True. Return (fig1, fig_cm).
    """
    fig1 = plot_history(hist)
    fig_cm = plot_confusion_matrix(y_true, y_pred, labelsPlot)
    if show:
        plt.show()
    return fig1, fig_cm