"""Static CUDA training preset definitions shared by the harness and runner."""

CV_MODELS = {
    16: (
        "convnext_xlarge.fb_in22k_ft_in1k", "convnextv2_huge.fcmae_ft_in1k",
        "vit_large_patch16_224.augreg_in21k_ft_in1k", "vit_huge_patch14_224.orig_in21k",
        "swin_large_patch4_window7_224.ms_in22k_ft_in1k",
    ),
    64: (
        "convnext_tiny.fb_in1k", "efficientnet_b0.ra_in1k", "mobilenetv3_large_100.ra_in1k",
        "resnet18.a1_in1k", "swin_tiny_patch4_window7_224.ms_in1k",
        "vit_tiny_patch16_224.augreg_in21k_ft_in1k", "convnext_base.fb_in22k_ft_in1k",
        "resnet101.a1h_in1k", "swin_base_patch4_window7_224.ms_in22k_ft_in1k",
        "vit_base_patch16_224.augreg_in21k_ft_in1k", "resnet50d",
    ),
}
NLP_MODELS = {
    4: ("bert-large-cased", "roberta-large"),
    16: (
        "albert-base-v2", "deberta-v3-small", "distilbert-base-cased", "gpt2",
        "roberta-base", "t5-small", "bert-base-cased",
    ),
}
TRAINING_CASES = {
    f"{model}-r{ranks}-b{batch}": (kind, model, ranks, batch)
    for kind, groups in (("cv", CV_MODELS), ("nlp", NLP_MODELS))
    for batch, models in groups.items()
    for model in models
    for ranks in (1, 2)
}
TRAINING_CASES.update({
    f"deberta-v3-large-r{ranks}-b{batch}": ("nlp", "deberta-v3-large", ranks, batch)
    for ranks in (1, 2)
    for batch in (1, 2)
})
EAGER_TRAINING = {
    "bert-large-cased-r2-b4", "roberta-large-r2-b4",
}
