from dataclasses import dataclass

import numpy as np


@dataclass
class Scaler:
    option: str | None = "zscore"       # Default: z-score
    range: tuple[float | int, float | int] | list[float | int] | None = (0,1)
    axis: int | tuple| None = -1 # Default: -1
    lower_percentile: float = 5.0
    upper_percentile: float = 95.0

    def __post_init__(self):
        # set condition for N and fault data
        self.option =self.option.strip().lower()
        if self.range and len(self.range) != 2:
            raise ValueError(f"Range must have exactly 2 elements, got {self.range!r}")

    def transform(
        self,
        data,
        option: str | None = None,
        range: tuple | float | None = None,
        axis: int | tuple| None = None,
    ):
        data = np.asarray(data, dtype=float)
        optionSel = option if option is not None else self.option
        range = range if range is not None else self.range
        axisTime = None if data.ndim == 1 else (self.axis if axis is None else axis)
        eps = 1e-10

        stats ={}
        def mean():
            if "mean"  not in stats:
                stats["mean"] = np.mean(data, axis=axisTime, keepdims=True)
            return stats["mean"]

        def std():
            if "std" not in stats:
                stats["std"] = np.std(data, axis=axisTime, keepdims=True)
            return stats["std"]
            
        def absmax():
            if "absmax" not in stats:
                stats["absmax"] = np.max(np.abs(data), axis=axisTime, keepdims=True)
            return stats["absmax"]

        def max():
            if "max" not in stats:
                stats["max"] = np.max(data, axis=axisTime, keepdims=True)
            return stats["max"]

        def min():
            if "min" not in stats:
                stats["min"] = np.min(data, axis=axisTime, keepdims=True)
            return stats["min"]

        def median():
            if "median" not in stats:
                stats["median"] = np.median(data, axis=axisTime, keepdims=True)
            return stats["median"]

        def sumsq():
            if "sumsq" not in stats:
                stats["sumsq"] = np.sum(data**2, axis=axisTime, keepdims=True)
            return stats["sumsq"]

        def q1():
            if "q1" not in stats:
                stats["q1"] = np.percentile(data, 25, method="hazen", axis=axisTime, keepdims=True)
            return stats["q1"]
            
        def q3():
            if "q3" not in stats:
                stats["q3"] = np.percentile(data, 75, method="hazen", axis=axisTime, keepdims=True)
            return stats["q3"]

        def iqr():
            if "iqr" not in stats:
                stats["iqr"] = q3() - q1()
            return stats["iqr"]
                
        match optionSel:
            case "decimal":
                # Decimal Scaling Normalization
                placeValue = np.ceil(np.log10(absmax() + 1e-10))
                scaled_data = data / (10**placeValue)

            case "gaussian":
                # Gaussian  Normalization
                scaled_data = (1 / (std() * np.sqrt(2 * np.pi))) * np.exp(
                    -0.5 * (((data - mean()) ** 2) / (std()**2))
                )

            case "linear":
                # Linear Scaling
                scaled_data = (data - min()) / (max() - min())

            case "minmax":
                # Min-Max Normalization
                scaled_data = ((data - min()) / (max() - min())) * (range[1] - range[0]) + range[0]

            case "zscore":
                # Z-Score Normalization / Standardization / Standard Normalization
                scaled_data = (data - mean()) / (std()+eps)

            case "robust":
                # Robust Scaling
                # Use hazen method to match with MATLAB's implementation
                scaled_data = (data - median()) / iqr()

            case "sigmoid":
                # Sigmoid Normalization
                scaled_data = 1 / (
                    (1 + np.exp(-(data - mean()) / (std()+eps))) + np.finfo(float).eps
                )

            case "tanh":
                # Tanh Estimator Normalization (Hampel)
                scaled_data = 0.5 * (np.tanh(0.01 * ((data - mean()) / std()))+1)

            case "maxabs":
                # Max-Abs Normalization
                scaled_data = data / absmax()

            case "tscore":
                # T-Score Normalization
                scaled_data = (data - mean()) / ((std()+eps) / np.sqrt(len(data)))

            case "mean":
                # Mean Normalization
                scaled_data = (data - mean()) / (max() - min())

            case "median":
                # Median Normalization
                scaled_data = (data - median()) / (max() - min())

            case "binary":
                # Binary Normalization
                scaled_data = (0.8 * (data - min())) / (max()- min()) + 0.1

            case "bipolar":
                # Bipolar Normalization
                scaled_data = 1.8 * (data - min())/ (max() - min()) - 0.9

            case "variation":
                # Vairation Normalization
                scaled_data = data* std()/mean()

            case "dils":
                # Decimal inverse logarithmic scaled normalization
                scaled_data = 1e-12 * 10 ** (0.1 * data) * 1e7

            case "rssv":
                # Relative sum square value (RSSV)
                scaled_data = data / sumsq()

            case "rlssv":
                # Relative logarithm sum square value (RLSSV)
                scaled_data = np.log(np.abs(data)) / np.log(sumsq())

            case "rmean":
                # Relative mean normalization
                scaled_data = data / mean()

            case "rstd":
                # Relative standard deviation normalization
                scaled_data = data / std()

            case "riqr":
                # Relative interquartile range normalization
                # Use hazen method to match with MATLAB's implementation
                scaled_data = data / iqr()

            case "ape1":
                # Absolute percent error normalization 1
                scaled_data = (mean()-data) / ((data + mean()) / 2)

            case "ape2":
                # Absolute percent error normalization 2
                scaled_data = (mean() - data) / mean()

            case "arctanape1":
                # Arctangent absolute percent error normalization 1
                scaled_data = np.arctan((mean() - data) / ((data + mean()) / 2))

            case "arctanape2":
                # Arctangent absolute percent error normalization 2
                scaled_data = np.arctan((mean() - data) / mean())

            case "softmax":
                # Softmax normalization
                scaled_data = np.exp(data) / np.sum(np.exp(data), axis=axisTime, keepdims=True)

            case "l1norm":
                # L1 Normalization
                scaled_data = data / np.sum(np.abs(data), axis=axisTime, keepdims=True)

            case "l2norm":
                # L2 Normalization
                scaled_data = data / np.sqrt(sumsq())

            case "winsor":
                # Winsorization Normalization
                lower_bound = np.percentile(data, self.lower_percentile, axis=axisTime, keepdims=True)
                upper_bound = np.percentile(data, self.upper_percentile, axis=axisTime, keepdims=True)
                scaled_data = np.clip(data, lower_bound, upper_bound)

        return scaled_data
