"""Chạy MỘT LẦN từ gốc repo:  python fix_i3d.py   (xong có thể xoá file này)

Sửa src/models/i3d.py mà KHÔNG làm mất code của TV3:
  1. nếu thiếu `load_pytorchvideo` (TV3/TV4 cần) -> khôi phục nguyên văn từ lịch sử git;
  2. thay lớp I3DBackbone bằng bản mới: pytorchvideo i3d_r50 hiện có 7 block
     [stem, res2, pool, res3, res4, res5, head] chứ không phải 6, nên không đánh chỉ số cố định nữa.
Chạy lại nhiều lần vẫn an toàn.
"""
import ast
import subprocess
import sys

P = "src/models/i3d.py"

NEW_CLASS = '''class I3DBackbone(nn.Module):
    """stem + 4 stage (res2..res5) của I3D-R50 (PyTorchVideo), bỏ head gốc.

    (B, 3, T, H, W) -> feature (B, 2048); head (ClsHead/MILHead) gắn riêng trong heads.py.
    Head gốc dùng AvgPool3d kích thước CỐ ĐỊNH cho đầu vào 224 nên được thay bằng AdaptiveAvgPool3d(1).
    pytorchvideo có thể chèn block không tham số (MaxPool3d giữa res2 và res3), nên "stage" ở đây là các block
    CÓ THAM SỐ theo thứ tự: self.stages[0] = stem, [1..4] = res2..res5.
    set_freeze("none" | "backbone" | "partial"): "partial" đóng băng stem + res2 + res3, chỉ fine-tune res4, res5.
    BatchNorm của phần bị đóng băng giữ nguyên thống kê khi train.
    """

    feat_dim = 2048

    def __init__(self, pretrained=True):
        super().__init__()
        try:
            from pytorchvideo.models.hub import i3d_r50
        except ImportError as e:
            raise ImportError("Cần cài pytorchvideo: pip install pytorchvideo") from e
        blocks = list(i3d_r50(pretrained=pretrained).blocks)
        body = blocks[:-1]  # bỏ head
        self.body = nn.ModuleList(body)
        self.stages = [b for b in body if any(True for _ in b.parameters())]  # không đăng ký lại (đã nằm trong body)
        if len(self.stages) != 5:
            raise RuntimeError(f"i3d_r50: kỳ vọng 5 block có tham số (stem + 4 stage), thấy {len(self.stages)}; "
                               f"các block: {[type(b).__name__ for b in blocks]}")
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.frozen = []

    def set_freeze(self, mode="none"):
        n = {"none": 0, "partial": 3, "backbone": 5}[mode]
        for i, stage in enumerate(self.stages):
            stage.requires_grad_(i >= n)
        self.frozen = self.stages[:n]
        return self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        for stage in self.frozen:
            stage.eval()
        return self

    def forward(self, x):
        for block in self.body:
            x = block(x)
        return self.pool(x).flatten(1)
'''


def git(*args):
    return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL)


def restore_helper(src):
    """Thêm load_pytorchvideo (nguyên văn) từ commit gần nhất còn có nó."""
    for rev in git("log", "--format=%h", "--", P).split():
        try:
            old = git("show", f"{rev}:{P}")
        except subprocess.CalledProcessError:
            continue
        tree = ast.parse(old)
        fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_pytorchvideo"]
        if not fns:
            continue
        imports = [ast.get_source_segment(old, n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        block = f"\n\n# khôi phục từ commit {rev}\n" + "\n".join(imports) + "\n\n\n" + ast.get_source_segment(old, fns[0]) + "\n"
        print(f"đã khôi phục load_pytorchvideo từ {rev}")
        return src.rstrip("\n") + "\n" + block
    sys.exit("Không tìm thấy load_pytorchvideo trong lịch sử git của src/models/i3d.py (đã git fetch/pull đủ chưa?)")


def main():
    src = open(P, encoding="utf-8").read()
    if "def load_pytorchvideo" not in src:
        src = restore_helper(src)
    tree = ast.parse(src)
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "I3DBackbone"), None)
    if cls is None:
        sys.exit("Không thấy lớp I3DBackbone trong i3d.py: file này không phải bản của TV2; gửi file cho mình xem.")
    old_cls = ast.get_source_segment(src, cls)
    if "self.body = nn.ModuleList" in old_cls:
        print("I3DBackbone đã là bản mới.")
    else:
        src = src.replace(old_cls, NEW_CLASS.rstrip("\n"))
        print("đã thay lớp I3DBackbone")
    ast.parse(src)  # chắc chắn file còn hợp lệ trước khi ghi
    open(P, "w", encoding="utf-8").write(src)


if __name__ == "__main__":
    main()
