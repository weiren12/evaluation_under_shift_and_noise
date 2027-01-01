import glob
import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.io as sio

from torch_custfunc.Scaler import Scaler
from torch_custfunc.Segmentation import Segmentation


@dataclass
class DataLoaderFunction:
    data: dict | None = None
    info_display: bool = True
    defaultPath: str | None = r"SET YOUR DEFAULT PATH IN YOUR DEVICE"
    fileNamePat = re.compile(
        r"^(?P<speed>(?:VS)?\d+(?:Hz|rpm)?)_"
        r"(?P<component1>(?:G|B)\d+)?"
        r"(?P<condition1>[A-Za-z]+)(?P<severity1>\d+)?"
        r"(?:_(?P<faultposition>\d+(?!\d*L)))?"
        r"(?:-(?P<component2>(?:G|B)\d+))?"
        r"((?:-)?(?P<condition2>[A-Za-z]+))?(?P<severity2>\d+)?"
        r"(?:_(?P<load>\d+L))?(?:_(?P<version>I\d+))?$"
    )

    @classmethod
    ## Categorize the category based on file name
    def tokenizeFilename(cls, dataFileName):
        validToken = cls.fileNamePat.match(dataFileName) # :vT = validToken
        if validToken:
            return {tokName: tokValue for tokName, tokValue in validToken.groupdict().items() if tokValue is not None}
        return validToken.groupdict() if validToken else None

    # Change Number to Dataset
    def identifyDatasetKey(self, dataset_key) -> str:
        inputKey = sorted(self.datasetName.keys())
        # Change Number to Related String
        if isinstance(dataset_key, int) or (isinstance(dataset_key, str) and dataset_key.isdigit()):
            idx = int(dataset_key) - 1
            if 0 <= idx < len(inputKey):
                return inputKey[idx]
            else:
                raise IndexError(f"Dataset index {dataset_key} out of range. Choose between 1 and {len(inputKey)}.")
        
        # String Input
        key = str(dataset_key).strip().lower()
        if key not in self.datasetName:
            raise ValueError(f"Unknown dataset '{dataset_key}'. Choose from: {inputKey}")
        return key
    

    ## Filter out the related file list
    def filterFileName(self, dataset_key,subfolder=None,exclude=None):
        if exclude is None:
            exclude = {"Seg_Data", "SNN_Test"}
        elif isinstance(exclude, str):
            exclude = {exclude}
        else:
            exclude = set(exclude)

        key = self.identifyDatasetKey(dataset_key)
        if key not in self.datasetName:
            raise ValueError(f"Unknown dataset '{dataset_key}'. Choose from：{sorted(self.datasetName)}")

        dataset_folder = self.datasetName[key]
        base_search_path = os.path.join(self.defaultPath, dataset_folder)
        # Applied for multiple subfolder
        if subfolder:
            if isinstance(subfolder,(list,tuple,set)):
                subfolders_to_search = list(subfolder)
            else:
                subfolders_to_search = [subfolder]
            search_paths = [os.path.join(base_search_path, sf) for sf in subfolders_to_search]
        else:
            search_paths = [base_search_path]

        all_files =[]
        for path in search_paths:
            all_files.extend(glob.glob(os.path.join(path, "**", "*.mat"), recursive=True))

        matchedPath = sorted([f for f in all_files if not any(excl_term in f for excl_term in exclude)])
        if not matchedPath:
            raise FileNotFoundError(f"No entries found for '{dataset_folder}' in {search_paths}")

        return matchedPath

    def preview_categories(self, dataset_key:str,subfolder=None):
        key = self.identifyDatasetKey(dataset_key)
        matched_paths = self.filterFileName(key, subfolder=subfolder)

        categories = {}
        valid_subfolders = set()
        unparsed = []

        for p in matched_paths:
            ## Categories Listing
            name = Path(p).stem
            token = self.tokenizeFilename(name)
            if token is None:
                unparsed.append(name)
                continue
            for tokName, tokValue in token.items():
                categories.setdefault(tokName, set()).add(tokValue)

            ## Subfolder Listing
            filepath = Path(p).parent
            if (
                filepath.is_dir()
                and not filepath.name.startswith(".")
                and filepath.name not in ["MAT_Extracted", "MAT_ExtractedData","Seg_Data","SNN_Test"]
            ):
                search_path = Path(self.defaultPath) / self.datasetName[key]
                if filepath != search_path and search_path in filepath.parents:
                    valid_subfolders.add(str(filepath.relative_to(search_path)))

        categories = {tokName: sorted(tokValueList) for tokName, tokValueList in categories.items()}
        valid_subfolders = sorted(valid_subfolders)

        print("=" * 75)
        print(f"Dataset: {self.datasetName[key]} ({key.upper()})")
        print(f"Description: {self.datasetDescription[key]}")
        print("=" * 75)
        print("Subfolder for Dataset:")
        if not valid_subfolders:
            print("Default and Only Subfolder is used: MAT_Extracted")
        else:
            for idx, folder_name in enumerate(valid_subfolders, 1):
                print(f'  [{idx}]  "{folder_name}"')
        print("=" * 75)
        print(f"{len(matched_paths)} file(s) found. Categories available:")
        for tokName, tokValueList in categories.items():
            print(f"  {tokName}: {tokValueList}")
        if unparsed:
            print(f"  (unparsed: {unparsed})")
        print("=" * 75)

        return categories
            
    def loadDataset(
        self,
        dataset_key,
        subfolder=None,
        channel=None,
        segmentation: Segmentation|None = None,
        scaler: Scaler|None=None,
        exclude_criteria=None,
        **category,
    ):
        key = self.identifyDatasetKey(dataset_key)
        matched_paths = self.filterFileName(key, subfolder=subfolder)

        if channel is None:
            if isinstance(self.datasetDefaultChannel, dict):
                channel = self.datasetDefaultChannel.get(key, -1)
            else:
                channel = self.datasetDefaultChannel

        dataOutput = {}
        unparsed =[]
        for fp_str in matched_paths:
            fp = Path(fp_str)
            name = fp.stem
            token = self.tokenizeFilename(name)
            if token is None:
                unparsed.append(name)
                if category:
                    continue
            else:
                if category:
                    is_normal = token.get("condition1") == "N"
                    match = True
                    for tokName, validTokValue in category.items():
                        token_value = token.get(tokName)
                        if is_normal and token_value is None:
                            continue          # normal file has no such token -> don't filter on it
                        if isinstance(validTokValue, (list, tuple, set)):
                            ok = token_value in validTokValue
                        else:
                            ok = token_value == validTokValue
                        if not ok:
                            match = False
                            break
                    if not match:
                        continue

                if exclude_criteria:
                    should_exclude = False
                    if isinstance(exclude_criteria, (list, tuple, set, str)):
                        excl_list = {exclude_criteria} if isinstance(exclude_criteria, str) else set(exclude_criteria)
                        candidates = set(token.values()) | {name}
                        # combined label, e.g. "ID1", matching buildLabels' default ("condition1", "severity1")
                        for condKey, sevKey in (("condition1", "severity1"), ("condition2", "severity2")):
                            if token.get(condKey):
                                candidates.add(f"{token[condKey]}{token.get(sevKey, '')}")
                        padded_name = f"_{name}_"
                        partial_hit = any(
                            f"_{e}_" in padded_name
                            for e in excl_list
                            if "_" in e
                        )
                        if candidates & excl_list or partial_hit:
                            should_exclude = True
                    elif isinstance(exclude_criteria, dict):
                        for tokName, excl_value in exclude_criteria.items():
                            token_value = token.get(tokName)
                            if isinstance(excl_value, (list, tuple, set)):
                                if token_value in excl_value:
                                    should_exclude = True
                                    break
                            else:
                                if token_value == excl_value:
                                    should_exclude = True
                                    break
                    if should_exclude:
                        continue
            try:
                dataLoaded = sio.loadmat(fp, simplify_cells=True)
                dataNP = np.asarray(dataLoaded["data"])
                axisTime = dataNP.shape.index(max(dataNP.shape)) 
                if axisTime == 1:
                    dataNP = np.transpose(dataNP)

                if dataNP.ndim > 1:
                    if channel == 'all':
                        data = dataNP
                    else:
                        data = dataNP[:,channel]
                else:
                    data = dataNP

            except Exception as e:
                print(f"  [skipped] {fp.name}: {e}")
                continue

            entryKey = name
            if entryKey in dataOutput:
                base = Path(self.defaultPath) / self.datasetName[key]
                entryKey = fp.relative_to(base).with_suffix("").as_posix()
                warnings.warn(f"Duplicate file name '{name}'. Stored as '{entryKey}'.")

            dataOutput[entryKey] = {"data": data, "token": token, "path": str(fp)}

            if segmentation is not None:
                dataOutput[entryKey]["dataSegmented"] = segmentation.runSegmentation(
                    data, scaler=scaler, token=token
                )

        print(f"Loaded {len(dataOutput)} file(s) for '{self.datasetName[key]}':")
        for name, tokenField in dataOutput.items():
            if isinstance(tokenField, dict) and "token" in tokenField:
                print(f"  - {name:20s} token={tokenField['token']}")
        if unparsed:
            print(f"  (no filename pattern matched for: {unparsed})")
        dataOutput["_datasetName"] = key.upper()
        return dataOutput

    def buildLabels(self, dataOutput, labelCriteria=("condition1", "severity1")):
        criteria_list = [labelCriteria] if isinstance(labelCriteria, str) else list(labelCriteria)

        def extractLabels(token_dict):
            if not token_dict or not any(token_dict.get(c) is not None for c in criteria_list):
                return None
            return "".join(str(token_dict.get(c, "")) for c in criteria_list)
        valid_entries = {
            k: v
            for k, v in dataOutput.items()
            if isinstance(v, dict) and not k.startswith("_")
        }

        # Convert String to Integer for Labels (String -> Integer)
        extracted = {
            name: extractLabels(val.get("token")) for name, val in valid_entries.items()
        }
        conditions = sorted({lbl for lbl in extracted.values() if lbl is not None})
        labelMap = {cond: i for i, cond in enumerate(conditions)}

        # Map files to integer labels
        fileLabels = {name: labelMap[lbl] for name, lbl in extracted.items() if lbl in labelMap}
        skipped = [
            k
            for k in dataOutput
            if isinstance(dataOutput[k], dict)
            and not k.startswith("_")
            and k not in fileLabels
        ]

        print(f"Generated {len(labelMap)} unique class label(s): {labelMap}")
        if skipped:
            print(f"  (no matching tokens found, excluded from labels: {list(skipped)})")

        return labelMap, fileLabels

    def buildDataset(self, dataOutput, labelCriteria=("condition1", "severity1")):
        labelMap, fileLabels = self.buildLabels(dataOutput, labelCriteria)

        valid_entries = {
            k: v
            for k, v in dataOutput.items()
            if isinstance(v, dict) and not k.startswith("_")
        }

        # Check if testMode was used (raw array vs dict)
        is_test_mode = any(
            isinstance(v.get("dataSegmented"), np.ndarray) 
            for v in valid_entries.values()
        )
        if is_test_mode:
            X_list, y_list = [], []
            for name, entry in dataOutput.items():
                if "dataSegmented" in entry and name in fileLabels:
                    windows = entry["dataSegmented"]
                    X_list.append(windows)
                    y_list.append(np.full(len(windows), fileLabels[name]))

            if not X_list:
                raise ValueError(f"No valid segmented data found for labelCriteria='{labelCriteria}'")

            return {
                "labelMap": labelMap,
                "X_test": np.concatenate(X_list, axis=0),
                "y_test": np.concatenate(y_list, axis=0),
            }

        # Standard dictionary split mode (testMode=False)
        splits = {"Training": [], "Validation": [], "Testing": []}
        labels = {"Training": [], "Validation": [], "Testing": []}

        for name, entry in dataOutput.items():
            if "dataSegmented" not in entry or name not in fileLabels:
                continue
            for split_name in splits:
                windows = entry["dataSegmented"][f"{split_name}Data"]
                splits[split_name].append(windows)
                labels[split_name].append(np.full(len(windows), fileLabels[name]))

        empty_splits = [s for s in splits if not splits[s]]
        if empty_splits:
            raise ValueError(f"No data available for split(s) {empty_splits}")

        result = {"labelMap": labelMap}
        for split_name, key_prefix in [("Training", "train"), ("Validation", "val"), ("Testing", "test")]:
            result[f"X_{key_prefix}"] = np.concatenate(splits[split_name], axis=0)
            result[f"y_{key_prefix}"] = np.concatenate(labels[split_name], axis=0)

        return result

    def combineDatasets(self,*datasets):
        if len(datasets) < 2:
            raise ValueError("combineDatasets needs at least 2 dataset dicts to combine")

        # 1. one shared labelMap, built from every class name seen anywhere
        allClasses = set()
        for ds in datasets:
            allClasses.update(ds["labelMap"].keys())
        unifiedLabelMap = {cls: i for i, cls in enumerate(sorted(allClasses))}

        combined = {"labelMap": unifiedLabelMap}
        for split_key in ["train", "val", "test"]:
            Xs, ys = [], []
            for ds in datasets:
                X_key, y_key = f"X_{split_key}", f"y_{split_key}"
                if X_key not in ds:
                    continue  # this dataset didn't have this split -- just skip it

                # 2. translate THIS dataset's local integer labels -> unified integers
                localIntToClass = {v: k for k, v in ds["labelMap"].items()}
                remap = np.array([unifiedLabelMap[localIntToClass[i]] for i in range(len(ds["labelMap"]))])
                ys.append(remap[ds[y_key]])   # fancy-indexing applies the remap to every label at once
                Xs.append(ds[X_key])

            if Xs:
                combined[f"X_{split_key}"] = np.concatenate(Xs, axis=0)
                combined[f"y_{split_key}"] = np.concatenate(ys, axis=0)

        return combined

    def combineLoaded(self, *loadedList):
        if not loadedList:
            raise ValueError("mergeLoaded needs at least 1 loaded dict")

        merged, names = {}, []
        for idx, loaded in enumerate(loadedList, 1):
            names.append(loaded.get("_datasetName", ""))
            for entryKey, entry in loaded.items():
                if entryKey.startswith("_"):
                    continue  # skip meta keys such as "_datasetName"
                if entryKey in merged:
                    newKey = f"{entryKey}#{idx}"
                    warnings.warn(f"Duplicate entry '{entryKey}' in input {idx}. Stored as '{newKey}'.")
                    entryKey = newKey
                merged[entryKey] = entry

        # one folder name, no duplicates, order kept: "CWRU" or "CWRU-PU"
        merged["_datasetName"] = "-".join(dict.fromkeys(n for n in names if n))
        return merged


    def refinedLabels (self, oriDataset, targetDataset):
        currentLabels = oriDataset.get("labelMap", {})
        targetLabels = targetDataset.get("labelMap", {})

        # Convert int to sting
        oldLabels = {v: k for k, v in currentLabels.items()}
        max_idx = max(currentLabels.values()) + 1 if currentLabels else 0
        remap_vector = np.zeros(max_idx, dtype=int)

        new_label_map = {}
        for old_int, class_name in oldLabels.items():
            if class_name in targetLabels:
                new_int = targetLabels[class_name]
                remap_vector[old_int] = new_int
                new_label_map[class_name] = new_int
            else:
                warnings.warn(
                    f"Class '{class_name}' not found in target labelMap. Keeping original integer."
                )
                remap_vector[old_int] = old_int
                new_label_map[class_name] = old_int

        # 3. Remap all y arrays in the dataset
        refined_dataset = {"labelMap": new_label_map}
        for key, value in oriDataset.items():
            if key.startswith("y_"):
                refined_dataset[key] = remap_vector[value]
            elif key != "labelMap":
                refined_dataset[key] = value

        return refined_dataset


## Information for Gear Dataset
@dataclass
class GearDatasetLoader(DataLoaderFunction):
    subMainFolder: str = "2. Gear"

    datasetName: dict = field(
        default_factory=lambda: {
            "aalto": "Aalto",
            "aeu": "AEU",
            "bjtu-rao": "BJTU-Rao",
            "bjut-wt": "BJUT-WT",
            "hust-gearbox": "HUST-Gearbox",
            "mcc5-thu": "MCC5-THU",
            "seu": "SEU",
            "um": "UM (Test_Rig_A)",
            "xjtu-gearbox": "XJTU-Gearbox",
            "xjtu-spurgear": "XJTU-SpurGear",
        }
    )
    datasetDescription: dict = field(
        default_factory=lambda: {
            "aalto": (
                "Sampling Rate: 16kHz\n"
                "Total 4 location of data in order of [A1, A2, A4, A3]\n"
                "Last Channel: A3 (Default channel)\n"
                "Version: 1-2 only (3-8 only has normal condition)\n"
                "Microppiting is abbriviated as pitting (P), Pitting is abbriviated as broken tooth (B)"
            ),
            "aeu": "Sampling Rate: 16kHz",
            "bjtu-rao": (
                "Sampling Rate: 16kHz\n"
                "Total Channel: 6 (11-16 from Gearbox)"
                "Default: 2nd Channel"
            ),
            "bjut-wt": (
                "Sampling Fequency: 48kHz\n"
                "Total Channel: 2 (2-axis) Data\n"
                "Default Channel: Last Channel - Y-axis Data"
            ),
            "hust-gearbox": (
                "Sampling Fequency: 25.6kHz\n"
                "Total Channel: 3 (3-axis) Data\n"
                "Default Channel: Last Channel - Z-axis Data"
            ),
            "mcc5-thu": (
                "Sampling Fequency: 12.8kHz\n"
                "Total Channel: 3 (3-axis) Data\n"
                "Default Channel: Last Channel - Z-axis Data\n"
                "Version: 1(VS), 2(VT), 3(VT-All)"
            ),
            "seu": (
                "Sampling Fequency: 5.12kHz\n"
                "Total Channel: 3 (3-axis) Data\n"
                "Default Channel: Last Channel - Z-axis Data"
            ),
            "um": (
                "Only Test-Rig A Dataset Available\n"
                "Sampling Fequency: 25.6kHz\n"
                "Only stored 2nd axis data for extracted data \n"
                "Default Channel: Last Channel - Z-axis Data"
            ),
            "xjtu-gearbox": (
                "Sampling Fequency: 20.48kHz\n"
                "Total Channel: 2 (2-axis) Data\n"
                "Default Channel: Last Channel - Y-axis Data"
            ),
            "xjtu-spurgear": (
                "Sampling Fequency: 12.8kHz\n"
                "Total Channel: 12 (12-location) Data\n"
                "Default Channel: 3rd location"
            ),
        }
    )

    datasetDefaultChannel: dict = field(
        default_factory=lambda: {
            "aeu"           : -1,  # Last channel
            "aalto"         : -1,  # A3 channel (last channel)
            "bjtu-rao"      : 1,   # 2nd channel (index 1)
            "bjut-wt"       : -1,  # Y-axis (last channel)
            "hust-gearbox"  : -1,  # Z-axis (last channel)
            "mcc5-thu"      : -1,  # Z-axis (last channel)
            "seu"           : -1,  # Z-axis (last channel)
            "um"            : -1,  # Z-axis (last channel)
            "xjtu-gearbox"  : -1,  # Y-axis (last channel)
            "xjtu-spurgear" : 2,  # 3rd location (index 2)
        }
    )
    def __post_init__(self):
        if self.defaultPath and not self.defaultPath.endswith(self.subMainFolder):
            self.defaultPath = os.path.join(self.defaultPath, self.subMainFolder)
        if self.info_display:
            print("=" * 75)
            print("CHOOSE YOUR GEAR DATASET")
            print("=" * 75)
            print("*You may input number or text in the form of 'dataset' for further action*") 
            print("*Default SubFolder: MAT_Extracted*") 
            print("*Available Subfolder Selection: UM*") 
            print("-" * 75)
            print("Available dataset keys you can use:")
            for idx, key in enumerate(sorted(self.datasetName.keys())):
                print(f"  [{idx+1}] - '{key}' ({self.datasetName[key]})")
            print("=" * 75 )

## Information for Bearing Dataset
@dataclass
class BearingDatasetLoader(DataLoaderFunction):
    subMainFolder: str = "1. Bearing"
    datasetName: dict = field(
        default_factory=lambda: {
            "aeu": "AEU",
            "bjtu-rao": "BJTU-RAO",
            "cwru": "CWRU",
            "dlr": "DLR",
            "hit": "HIT",
            "hit-mfs": "HIT-MFS",
            "hit-sm": "HIT-SM",
            "hust-bearing": "HUST-Bearing",
            "jnu": "JNU",
            "kaist": "KAIST",
            "mafaulda": "MaFaulDa",
            "mfpt": "MFPT",
            "ncra": "NCRA",
            "pu": "PU",
            "seu": "SEU",
            "susu": "SUSU",
            "ua": "UA",
            "uo": "UO",
            "uored-vafcls": "UORED-VAFCLS",
            "uos": "UoS",
            "xjtu-gearbox": "XJTU-Gearbox",
        }
    )
    datasetDescription: dict = field(
        default_factory=lambda: {
            "aeu": (
                "Sampling Rate: 16kHz\n"
                "Bearing Model: NU205\n"
                "Total Channel: 3, Stored X,Y,Z-axis data for extracted data\n"
                "Default: Last channel - Z-axis (Vertical) data"
            ),
            "bjtu-rao": (
                "Sampling Rate: 16kHz\n"
                "Bearing Model:\n"
                "Motor: SKF 6205-2RSH\n"
                "Axlebox: HRB 352213\n"
                "Gearbox: HRB 32305\n"
                "Total Channel: 6 (11-16 from Gearbox)\n"
                "Default: 2nd Channel"
            ),
            "cwru": (
                "Sampling Fequency: 12kHz & 48kHz\n"
                "Total Channel: 1\n"
                "Bearing Model:\n"
                "Drive End (DE): SKF 6205-2RSH\n"
                "Fan End (FE)  : SKF 6203-2RSH\n"
                "Don't use Severities 4 data\n"
                "Version: 1-DE, 2-FE, 3-BA"
            ),
            "dlr": (
                "Sampling Fequency: 25.6kHz\n"
                "Total Channel: 1\n"
                "Bearing Model: FAG QJ212TVP\n"
                "Don't use Severities 4 data\n"
                "Version: 1-DE, 2-FE, 3-BA"
            ),
            "hit": (
                "Sampling Fequency: 25kHz\n"
                "Total Channel: 4\n"
                "Default: 2nd Channel\n"
                "Severities: ID (1-2)"
            ),
            "hit-mfs": (
                "Sampling Fequency: 51.2kHz\nTotal Channel: 1\nBearingModel:6205"
            ),
            "hit-sm": (
                "Sampling Fequency: 51.2kHz\nTotal Channel: 1\nBearingModel:6205"
            ),
            "hust-bearing": (
                "Sampling Fequency: 51.2kHz\n"
                "Total Channel: 1\n"
                "Bearing Model: 6204 - 6208\n"
                "Version(I): 4-8 (Suggest 5-8 [Based on Bearing Model]"
            ),
            "jnu": (
                "Sampling Fequency: 50kHz\nTotal Channel: 1\nBearingModel: N205 & NU205"
            ),
            "kaist": (
                "Sampling Fequency: 50kHz\n"
                "Total Channel: 4 (1st location x & y, 2nd location x & y)\n"
                "Default: Last Channel\n"
                "Bearing Model: NSK 6205 DDU\n"
                "Severities: 1-3 (1-5: Unbalance)"
            ),
            "mafaulda": (
                "Sampling Fequency: 51.2kHz\n"
                "Total Channel: 6 (underhang & overhang - axial and tangential)\n"
                "Default: Last Channel\n"
                "Bearing: 1\n"
                "MH (Horizontal Missalignment): 1-4\n"
                "MV (Vertical Missalignment)  : 1-6\n"
                "UB (Imbalance)               : 1-7\n"
                "Version: 1-2, I1: OverHang, I2: UnderHang (Only for Bearing)\n"
                "* Load and Version only for bearing\n"
                "* Normal data is set to 0L and I1, just for running dynamic in dataloader"
            ),
            "mfpt": (
                "Sampling Fequency: 97.656kHz(7L), 48.828kHz\n"
                "Total Channel: 1\n"
                "Load: 1-7 (25, 50, 100, 150, 200, 250, 270(7L_v), 300 )\n"
                "Installation: 1-3 (7L OD)"
            ),
            "ncra": (
                "Sampling Fequency: 10.239kHz\n"
                "Total Channel: 1\n"
                "Bearing Model: 6204-2Z/C3\n"
                "Load: 1-7 (N-1L)(0.7, 0.9, 1.1, 1.3, 1.5, 1.7)"
            ),
            "pu": (
                "Sampling Fequency: 64kHz\n"
                "Total Channel: 1\n"
                "Bearing Model: 6203\n"
                "Severities: 1-4\n"
                "* Normally (2-3)\n"
                "* 1: EDM, other all +1\n"
                "Load: 1-3 - [1: M07_F10, 2: M07_F04, 3: M01_F10]\n"
                "Version: [No1][No2]\n"
                "No1： 1： Artificial Fault, No2: Natural Fault\n"
                "No2: Different Bearing"
            ),
            "seu": (
                "Sampling Fequency: 5.12kHz\n"
                "Total Channel: 3 (3-axis) Data\n"
                "Default Channel: Last Channel - Z-axis Data"
            ),
            "susu": (
                "Sampling Fequency: 31.175kHz\n"
                "Total Channel: 3 (3-axis) Data\n"
                "Bearing Model: ER16k\n"
                "Default Channel: Last Channel"
            ),
            "ua": (
                "Sampling Fequency: 6.4kHz\n"
                "Total Channel: 7 \n"
                "Bearing Model: ER12k/ER16k \n"
                "Channel Info: Gearbox, B1:Axial, horizontal, vertical, B2: B1:Axial, horizontal, vertical\n"
                "Default Channel: Last Channel"
            ),
            "uo": (
                "Sampling Fequency: 200kHz\n"
                "Total Channel: 1 \n"
                "Bearing Model: ER16k \n"
                "Speed(Hz): VS[No1][No2]\n"
                "No1: \n"
                "1: Increasing Speed\n"
                "2: Decreasing Speed\n"
                "3: Increasing then Decreasing Speed\n"
                "4: Decreasing then Increasing Speed\n"
                "No2: Speed Variation"
            ),
            "uored-vafcls": (
                "Sampling Fequency: 42kHz\n"
                "Total Channel: 1 \n"
                "Bearing Model:NSK 6203ZZ/FAFNIR203KD \n"
                "Severities: 1-2 (1: Developing Fault, 2: Faulty)\n"
                "Version:1-5 (Different Bearing)\n"
                "Version 6-20 only for Normal Bearing"
            ),
            "uos": (
                "Sampling Fequency: 16kHz\n"
                "Total Channel: 1 \n"
                "Bearing Model: 6204, N204, 30204\n"
                "Condition::  BD, ID, OD, LB, UB, MB (Can use combination fault of LB, UB and MB as cross domain analysis)\n"
                "Severities: 1-3 (1: Bearing Case, 1-3: Shaft Problem [LB, UB, MB])\n"
                "Version: 1-3 (Different Bearing Model), I1: 6204, I2: N204, I3: 30204"
            ),
            "xjtu-gearbox": (
                "Sampling Fequency: 20.48kHz\nTotal Channel: 2 (X & Y Axis)"
            ),
        }
    )

    datasetDefaultChannel: dict = field(
        default_factory=lambda: {
            "aeu"           : -1, # Last channel - Z-axis (Vertical) data
            "bjtu-rao"      : 1,  # 2nd channel (index 1)
            "cwru"          : -1, # Only 1 channel
            "dlr"           : -1, # Only 1 channel
            "hit"           : -1, # Last locationl
            "hit-mfs"       : -1, # Only 1 channel
            "hit-sm"        : -1, # Only 1 channel
            "hust-bearing"  : -1, # Only 1 channel
            "jnu"           : -1, # Only 1 channel
            "kaist"         : 1,  # 1st channel y-axis
            "mafaulda"      : -1, # Last channel
            "mfpt"          : -1, # Only 1 channel
            "ncra"          : -1, # Last Channel
            "pu"            : -1, # Only 1 channel
            "seu"           : -1, # Last channel - Z axis
            "susu"          : -1, # Last channel - Z axis
            "ua"            : -1, # Last channel Vertical B2
            "uo"            : -1, # Only 1 channel 
            "uored-vafcls"  : -1, # Only 1 channel
            "uos"           : -1, # Only 1 channel
            "xjtu-gearbox"  : -1, # Last channel
        }
    )

    def __post_init__(self):
        if self.defaultPath and not self.defaultPath.endswith(self.subMainFolder):
            self.defaultPath = os.path.join(self.defaultPath, self.subMainFolder)
        if self.info_display:
            print("=" * 75)
            print("CHOOSE YOUR BEARING DATASET")
            print("=" * 75)
            print("*You may input number or text in the form of 'dataset' for further action*") 
            print("*Default SubFolder: MAT_Extracted*") 
            print("*Available Subfolder Selection: AEU, BJTU-Rao, CWRU, MauFaulDa Dataset*") 
            print("-" * 75)
            print("Available dataset keys you can use:")
            for idx, key in enumerate(sorted(self.datasetName.keys())):
                print(f"  [{idx+1}] - '{key}' ({self.datasetName[key]})")
            print("=" * 75 )


## Experiment Bearing Dataset
@dataclass
class MKGBearingDatasetLoader(DataLoaderFunction):
    subMainFolder: str = "MKG-JB//1. Bearing"

    def __post_init__(self):
        self.datasetName = {}
        self.datasetDescription = {}
        if self.defaultPath and not self.defaultPath.endswith(self.subMainFolder):
            self.defaultPath = os.path.join(self.defaultPath, self.subMainFolder)

        base_path = Path(self.defaultPath)
        # Scan for dynamic directories
        if base_path.exists() and base_path.is_dir():
            folder_dirs = [d for d in base_path.iterdir() if d.is_dir() and not d.name.startswith(".")]
            
            for folder in folder_dirs:
                # Key is normalized to lowercase string
                key = folder.name.strip().lower()
                
                # Dynamic Mappings
                self.datasetName[key] = folder.name
                self.datasetDescription[key] = ""  # No description required
                self.datasetDefaultChannel[key] = 0  # Set default channel to 1
        else:
            warnings.warn(f"Directory non-existent: {base_path}")

        if self.info_display:
            print("=" * 75)
            print("CHOOSE YOUR MKG BEARING DATASET BASED ON DATE")
            print("=" * 75)
            print("*You may input number or text in the form of 'dataset' for further action*") 
            print("-" * 75)
            print("Available dataset keys you can use:")
            for idx, key in enumerate(sorted(self.datasetName.keys())):
                print(f"  [{idx+1}] - '{key}' ({self.datasetName[key]})")
            print("=" * 75 )

## Experiment Gear Dataset
@dataclass
class MKGGearDatasetLoader(DataLoaderFunction):
    subMainFolder: str = "MKG-JB//2. Gear"

    def __post_init__(self):
        self.datasetName = {}
        self.datasetDescription = {}
        if self.defaultPath and not self.defaultPath.endswith(self.subMainFolder):
            self.defaultPath = os.path.join(self.defaultPath, self.subMainFolder)

        base_path = Path(self.defaultPath)
        # Scan for dynamic directories
        if base_path.exists() and base_path.is_dir():
            folder_dirs = [d for d in base_path.iterdir() if d.is_dir() and not d.name.startswith(".")]
            
            for folder in folder_dirs:
                # Key is normalized to lowercase string
                key = folder.name.strip().lower()
                
                # Dynamic Mappings
                self.datasetName[key] = folder.name
                self.datasetDescription[key] = ""  # No description required
                self.datasetDefaultChannel[key] = 0  # Set default channel to 1
        else:
            warnings.warn(f"Directory non-existent: {base_path}")

        if self.info_display:
            print("=" * 75)
            print("CHOOSE YOUR MKG GEAR DATASET BASED ON DATE")
            print("=" * 75)
            print("*You may input number or text in the form of 'dataset' for further action*") 
            print("-" * 75)
            print("Available dataset keys you can use:")
            for idx, key in enumerate(sorted(self.datasetName.keys())):
                print(f"  [{idx+1}] - '{key}' ({self.datasetName[key]})")
            print("=" * 75 )

## IKG Bearing Dataset
@dataclass
class IKGBearingDatasetLoader(DataLoaderFunction):
    subMainFolder: str = "IKG-KL"

    def __post_init__(self):
        self.datasetName = {}
        self.datasetDescription = {}
        self.datasetDefaultChannel = {}
        if self.defaultPath and not self.defaultPath.endswith(self.subMainFolder):
            self.defaultPath = os.path.join(self.defaultPath, self.subMainFolder)

        base_path = Path(self.defaultPath)
        # Scan for dynamic directories
        if base_path.exists() and base_path.is_dir():
            folder_dirs = [d for d in base_path.iterdir() if d.is_dir() and not d.name.startswith(".")]
            
            for folder in folder_dirs:
                # Key is normalized to lowercase string
                key = folder.name.strip().lower()
                
                # Dynamic Mappings
                self.datasetName[key] = folder.name
                self.datasetDescription[key] = ""  # No description required
                self.datasetDefaultChannel[key] = 0  # Set default channel to 1
        else:
            warnings.warn(f"Directory non-existent: {base_path}")

        if self.info_display:
            print("=" * 75)
            print("CHOOSE YOUR IKG BEARING DATASET BASED ON DATE")
            print("=" * 75)
            print("*You may input number or text in the form of 'dataset' for further action*") 
            print("-" * 75)
            print("Available dataset keys you can use:")
            for idx, key in enumerate(sorted(self.datasetName.keys())):
                print(f"  [{idx+1}] - '{key}' ({self.datasetName[key]})")
            print("=" * 75 )

