import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class FileStoring:
    defaultPath: str | None = r"SET YOUR DEFAULT PATH IN YOUR DEVICE"  
    imbalanceVal: int | str | None = None
    noisedB: int | str | None = None
    modelName: str | None = None  
    trainNum: int | str | None = None
    noEpoch: int | str | None = None
    iteration: int | str  = 1
    oriFs: int = field(kw_only=True)
    newFs: int | None = field(default=None, kw_only=True)
    fileNamePat = re.compile(
        r"^(?P<date>\d{8})"
        r"(?P<Model>[A-Za-z_]+)_"
        r"(?P<speed>(?:VS)?\d+(?:Hz|rpm)?)_"
        r"(?P<component1>(?:G|B)\d+)?"
        r"(?P<totalClass>\d+)C"
        r"(?P<severity1>\d+)?"
        r"(?:_(?P<faultposition>\d+(?!\d*L)))?"
        r"(?:-(?P<component2>(?:G|B)\d+))?"
        r"((?:-)?(?P<condition2>[A-Za-z]+))?(?P<severity2>\d+)?"
        r"(?:_(?P<load>\d+L))?(?:_(?P<version>I?\d+))?"
        r"(?:_(?P<noisedB>[\d+-]+dB))?"
        r"(?:_(?P<ImbalanceValue>IB?[\d.]+))?"
        r"(?:_(?P<CrossDomainCondition>CD[A-Za-z0-9-]+))?"
        r"(?:_(?P<TrNum>[\d+-]+Tr))?"
        r"(?:_(?P<NoEP>[\d]+ep))?"
        r"(?P<iteration>[\d]+)?"
        r"_fs(?P<oriFs>[\d]+)"
        r"(?:-(?P<newFs>[\d]+))?"
        r"(?P<ext>)$"
    )

    def __post_init__(self):
        """Runs automatically after object creation to clean and format attributes."""
        # Standardize strings and unit suffixes
        self.trainNum = f"{self.trainNum}Tr" if not str(self.trainNum).endswith("Tr") else str(self.trainNum)
        self.noEpoch = f"{self.noEpoch}ep" if not str(self.noEpoch).endswith("ep") else str(self.noEpoch)
        self.iteration = str(self.iteration)
        self.target_path = Path(self.defaultPath)
        if self.imbalanceVal is not None:
            self.imbalanceVal = f"IB{self.imbalanceVal}" if not str(self.imbalanceVal).startswith("IB") else str(self.imbalanceVal)
        if self.noisedB is not None:
            self.noisedB = f"{self.noisedB}dB" if not str(self.noisedB).endswith("dB") else str(self.noisedB)
        if self.oriFs is None:
            raise ValueError("oriFs (original sampling frequency) is required.")
        self.oriFs = int(self.oriFs)
        if self.newFs is not None:
            self.newFs = int(self.newFs)


    def checkKey(self,dataLoaded, datasetBuild):
        categories={}
        for name, entry in dataLoaded.items():
            if isinstance(entry, dict) and not name.startswith("_"):
                for tokName, tokValue in entry.get("token", {}).items():
                    categories.setdefault(tokName, set()).add(str(tokValue))

        unique_categories = {k: sorted(v) for k, v in categories.items()}
        totalClass = len(datasetBuild["labelMap"])

        return unique_categories, totalClass

    def joinKey(self,unique_categories:dict)-> dict:
        formatted = {}

        for k, v in unique_categories.items():
            raw_str = "".join(v)
            if "condition" in k:
                formatted[k] = v if isinstance(v, list) else [raw_str]
            elif "speed" in k: 
                unit = "rpm" if any("rpm" in item for item in v) else "Hz"
                existVS = any(item.startswith("VS") for item in v)
                speed_nums = [item.removeprefix("VS").removesuffix("Hz").removesuffix("rpm")for item in v]
                prefix = "VS" if existVS else ""
                formatted[k] = f"{prefix}{''.join(speed_nums)}{unit}"
            elif "version" in k:
                verNew = [item.removeprefix("I") for item in v]
                formatted[k] = f"I{''.join(verNew)}"
            elif "load" in k:
                loadNew = [item.removesuffix("L") for item in v]
                formatted[k] = f"{''.join(loadNew)}L"
            else:
                formatted[k] =raw_str

        return formatted



    def checkDiff(self, sourceDict: dict, targetDict: dict) -> str:
        prefixes = {"severity1": "C", "severity2": "C"}
        diffs = []
        all_keys = sorted(sourceDict.keys() | targetDict.keys())

        for key in all_keys:
            val1 = sourceDict.get(key, "")
            val2 = targetDict.get(key, "")

            if val1 != val2:
                s2 = "".join(val2) if isinstance(val2, list) else str(val2)
                if s2:  # skip keys that the target set does not have
                    diffs.append(f"{prefixes.get(key, '')}{s2}")

        return f"CD{'-'.join(diffs)}" if diffs else ""

    def buildFileName(self, model_name: str, meta: dict, total_class: int, crossdomainInfo: str|None = "") -> str:
        """Assembles a structured filename dynamically based on existing key parameters."""
        primary_block = f"{model_name}_{meta.get('speed', '')}_{total_class}C{meta.get('severity1', '')}"

        if meta.get("faultposition"):
            primary_block += f"_{meta['faultposition']}"

        # Optional Suffixes
        optional_suffixes = [
            meta.get("load"),
            meta.get("version"),
            self.noisedB if self.noisedB else None,
            self.imbalanceVal if self.imbalanceVal else None,
            crossdomainInfo if crossdomainInfo else None,
        ]
        valid_optional = [str(s) for s in optional_suffixes if s]

        fsBlock = f"Fs{self.oriFs}" + (f"-{self.newFs}" if self.newFs else "")

        # Mandatory Suffixes from dataclass attributes
        mandatory_suffixes = [self.trainNum, f"{self.noEpoch}{self.iteration}", fsBlock]

        # Assemble full name
        filename = "_".join([primary_block] + valid_optional + mandatory_suffixes)



        return f"{filename}"

    def generateFileName(    
            self,
            sourceDataLoaded,
            sourceDatasetBuild,
            targetDataLoaded: dict | None = None,
            targetDatasetBuild: dict | None = None,
            ext: str | None =".pth"):

        datasetName = sourceDataLoaded.get("_datasetName", {})
        if isinstance(datasetName, str):
            dsName = datasetName
        elif isinstance(datasetName, dict):
            dsName = [k for k in datasetName.keys() if not k.startswith("_")]
            dsName = "-".join(dsName) if dsName else "UnknownDataset"
        else:
            dsName = str(datasetName)
        uniqSourceDataCat, totalSourceClass = self.checkKey(sourceDataLoaded, sourceDatasetBuild)
        uniqSourceDataStr = self.joinKey(uniqSourceDataCat)

        diff =""
        if targetDataLoaded and targetDatasetBuild is not None:
            targetDataCat,_ = self.checkKey(targetDataLoaded, targetDatasetBuild)
            uniqTargetDataStr = self.joinKey(targetDataCat)
            diff = self.checkDiff(uniqSourceDataStr,uniqTargetDataStr)

        # Build filename and path
        filename = self.buildFileName(self.modelName, uniqSourceDataStr, totalSourceClass, diff)
        full_path = self.target_path / dsName / f"{filename}{ext}"
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        if full_path.exists():
            print(f"[Warning] File already exists and will be overwritten: {full_path}")
        # Or raise FileExistsError(f"File {full_path} already exists!")

        return str(full_path)
