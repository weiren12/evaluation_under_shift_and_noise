from dataclasses import dataclass


@dataclass
class EarlyStopping:
    accValLim: int = 30             # consecutive epochs val acc must be >= accThreshold
    lossPatienceLim: int = 10      # consecutive epochs val/train loss must stay under their limits
    vallossLim: float = 0.05       # val-loss threshold
    trainlossLim: float = 0.0025   # train-loss threshold
    accThreshold: float = 100.0    # use 1.0 if accuracy is a 0-1 fraction
    verbose: bool = False

    best_accVal: float | None = None
    accValPatience: int = 0
    lossValPatience: int = 0
    lossTrPatience: int = 0
    stop_training: bool = False

    def reset(self):
        self.best_accVal = None
        self.accValPatience = 0
        self.lossValPatience = 0
        self.lossTrPatience = 0
        self.stop_training = False

    def check_early_stop(self, val_acc: float, val_loss: float, train_loss: float):
        # track true best value
        if self.best_accVal is None or val_acc > self.best_accVal:
            self.best_accVal = val_acc

        # count CONSECUTIVE epochs meeting each criterion; reset otherwise
        self.accValPatience = self.accValPatience + 1 if val_acc >= self.accThreshold else 0
        self.lossValPatience = self.lossValPatience + 1 if val_loss <= self.vallossLim else 0
        self.lossTrPatience = self.lossTrPatience + 1 if train_loss <= self.trainlossLim else 0

        if (
            self.accValPatience >= self.accValLim
            or self.lossValPatience >= self.lossPatienceLim
            or self.lossTrPatience >= self.lossPatienceLim
        ):
            self.stop_training = True
            if self.verbose:
                print("Early stopping triggered.")

