from transformers import SegformerModel



model = SegformerModel.from_pretrained(
    r"D:\MLprojects\Latest_work\SemanticSegmentation\SegFomer\pretraind",
    local_files_only=True,
)