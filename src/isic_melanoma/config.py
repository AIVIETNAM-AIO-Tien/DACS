"""
    from .config import Config
    base = Config()                        
    ft5 = replace(base, exp_name="ft_5", unfreeze_blocks=5)  # một thí nghiệm = một Config
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

AUGMENT_CHOICES = ("none", "geometric")
MOBILENET_V2_N_FEATURE_MODULES = 19  # features[0..18]

def _env_path(var: str, default: Path) -> Path:
    return Path(os.environ.get(var, default))

def _env_int(var: str, default: int) -> int:
    return int(os.environ.get(var, default))

@dataclass(frozen=True)
class Config:
    data_dir: Path = field(default_factory=lambda: _env_path("DATA_DIR", PROJECT_ROOT / "data" / "raw"))
    splits_dir: Path = field(default_factory=lambda: _env_path("SPLITS_DIR", PROJECT_ROOT / "data" / "splits"))
    results_dir: Path = field(default_factory=lambda: _env_path("RESULTS_DIR", PROJECT_ROOT / "results"))        

    img_size: int = 224
    n_benign: int = 5000      # số ảnh lành tính lấy mẫu
    split_seed: int = 42      
    n_splits_test: int = 7    #  1/7 bệnh nhân vào test
    n_splits_val: int = 6     #  1/6 số bệnh nhân còn lại vào validation

    # ------------------------------------------------------------------
    # Cross-validation cho ablation (test giữ nguyên như benchmark)
    # ------------------------------------------------------------------
    n_folds: int = 5
    train_seed: int = 0       # seed gốc: fold k dùng seed = train_seed + k
    

    batch_size: int = 32
    num_workers: int = field(default_factory=lambda: _env_int("NUM_WORKERS", 4))
    lr: float = 1e-3
    lr_backbone: float = 1e-5 # learning rate (fine-tune)
    weight_decay: float = 1e-4
    max_epochs: int = 25
    patience: int = 5                # early stopping theo selection_metric trên validation
    use_class_weight: bool = True    
    selection_metric: str = "val_auc"          # chọn epoch tốt nhất và backbone tốt nhất

    # ------------------------------------------------------------------
    # ablation
    # ------------------------------------------------------------------
    exp_name: str = "baseline"
    backbone: str = "mobilenet_v2"
    unfreeze_blocks: int = 0         # 0 = head-only; N = mở khóa N module cuối của `features`
    augment: str = "geometric"       # "none" | "geometric" 
    hair_removal: bool = False       # xóa lông cho train, val VÀ test
 
    backbones: tuple[str, ...] = ("resnet18", "mobilenet_v2", "efficientnet_b0")
    train_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)   
    
    def __post_init__(self) -> None:
        if self.augment not in AUGMENT_CHOICES:
            raise ValueError(f"augment phải thuộc {AUGMENT_CHOICES}, nhận được '{self.augment}'")
        if self.n_folds < 2:
            raise ValueError("n_folds phải >= 2")
        if not 0 <= self.unfreeze_blocks <= MOBILENET_V2_N_FEATURE_MODULES:
            raise ValueError(f"unfreeze_blocks phải trong [0, {MOBILENET_V2_N_FEATURE_MODULES}]")
        if self.unfreeze_blocks > 0 and self.backbone != "mobilenet_v2":
            raise ValueError("unfreeze_blocks hiện chỉ hỗ trợ mobilenet_v2")

    @property
    def train_csv(self) -> Path:
        return self.data_dir / "train.csv"

    @property
    def jpeg_dir(self) -> Path:
        return self.data_dir / "jpeg" / "train"

    @property
    def split_csv(self) -> Path:
        return self.splits_dir / f"split_seed{self.split_seed}_nb{self.n_benign}.csv"
    
    @property
    def cv_split_csv(self) -> Path:
        """Split cho ablation: tập test giữ nguyên, phần còn lại có thêm cột `fold`."""
        return self.splits_dir / f"cv_split_seed{self.split_seed}_nb{self.n_benign}_k{self.n_folds}.csv"

    @property
    def image_cache_dir(self) -> Path:
        """Thư mục ảnh đã resize (và đã xóa lông nếu hair_removal=True)."""
        suffix = "_hair" if self.hair_removal else ""
        return self.data_dir / "processed" / f"jpeg_{self.img_size}{suffix}"

    @property
    def predictions_dir(self) -> Path:
        return self.results_dir / "predictions"

    @property
    def checkpoints_dir(self) -> Path:
        return self.results_dir / "checkpoints"

    @property
    def benchmark_csv(self) -> Path:
        return self.results_dir / "benchmark.csv"
    
    @property
    def ablation_csv(self) -> Path:
        return self.results_dir / "ablation_runs.csv"


    def run_name(self, fold: int) -> str:
        """Tên dùng cho file kết quả: có exp_name để không ghi đè lên benchmark/thí nghiệm khác."""
        return f"{self.exp_name}_{self.backbone}_fold{fold}"

    def fold_seed(self, fold: int) -> int:
        return self.train_seed + fold

    def ensure_dirs(self) -> None:
        self.splits_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
