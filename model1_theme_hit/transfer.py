import pandas as pd

df = pd.read_csv("theme_labels_long_new.csv")

# 过滤掉 theme=none 的行（不携带标签信息）
df_themes = df[df["theme"] != "none"].copy()

# 获取所有实际主题（按字母排序，保证列顺序稳定）
theme_labels = sorted(df_themes["theme"].unique().tolist())

# pivot：每个 review_id x theme -> theme_hit（0/1），缺失填0
label_df = df_themes.pivot_table(
    index="review_id",
    columns="theme",
    values="theme_hit",
    aggfunc="max"   # 同一主题多行时取最大（即命中为1）
).fillna(0).astype(int).reset_index()

label_df.columns.name = None  # 去掉列名的name

# 基础元信息列（每条评论唯一）
meta_cols = ["review_id", "game_name", "appid", "recommended",
             "review", "_recommended_binary"]
meta_df = df[meta_cols].drop_duplicates(subset=["review_id"])

# 合并
wide_df = meta_df.merge(label_df, on="review_id", how="left")

# 对 theme 列的 NaN 填0（即所有主题均未命中的评论）
wide_df[theme_labels] = wide_df[theme_labels].fillna(0).astype(int)

wide_df.to_csv("theme_labels_wide_new.csv", index=False)

print(f"Shape: {wide_df.shape[0]} rows x {wide_df.shape[1]} cols")
print(f"Theme label columns: {theme_labels}")
print(f"\nLabel distribution:")
print(wide_df[theme_labels].sum().to_string())
print(f"\nMulti-label stats (labels per review):")
label_counts = wide_df[theme_labels].sum(axis=1)
print(label_counts.value_counts().sort_index().to_string())
