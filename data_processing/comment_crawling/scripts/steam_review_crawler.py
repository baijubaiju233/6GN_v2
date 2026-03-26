import requests
import time
import pandas as pd
import os

GAME_ID_FILE = "game_id.csv"
TARGET_COMMENT_LIMIT = 20000
NEGATIVE_MAX_LIMIT = 8000
RATIO_THRESHOLD = 9.0
SLEEP_SECS = 1.0

session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36"
})


def load_game_list(game_id_file):
    """读取 game_id.csv"""
    if not os.path.exists(game_id_file):
        df = pd.DataFrame(columns=["appid", "game_name", "completed", "checkpoint", "total_comments", "negative_count"])
        df.to_csv(game_id_file, index=False, encoding="utf-8-sig")
        print(f"未找到 {game_id_file}，已创建空模板，请填写 appid 后运行。")
        return df

    df = pd.read_csv(game_id_file, dtype=str, encoding="utf-8-sig").fillna("")
    for col in ["appid", "game_name", "completed", "checkpoint", "total_comments", "negative_count"]:
        if col not in df.columns:
            df[col] = ""
    return df[["appid", "game_name", "completed", "checkpoint", "total_comments", "negative_count"]]


def save_progress(game_df, path):
    """定时将爬取结果存在本地"""
    game_df.to_csv(path, index=False, encoding="utf-8-sig")


def parse_checkpoint(cp):
    """解析 checkpoint ，读取爬取进度"""
    """返回 stage 和 cursor"""
    stage, cursor = "all", "*"
    if isinstance(cp, str) and cp.strip():
        for part in cp.split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                if k.strip() == "stage": stage = v.strip() or stage
                if k.strip() == "cursor": cursor = v.strip() or cursor
    return stage, cursor


def get_review_summary(appid):
    """读取 Steam 评论汇总（总数/正评/差评）。"""
    url = f"https://store.steampowered.com/appreviews/{appid}?json=1"
    params = {
        "filter": "all",
        "language": "english",
        "day_range": 9999,
        "num_per_page": 1,
        "cursor": "*",
        "purchase_type": "all",
    }

    response = session.get(url, params=params, timeout=10)
    response_data = response.json()
    query_summary = response_data.get("query_summary", {})

    total = int(query_summary.get("total_reviews", 0) or 0)
    pos= int(query_summary.get("total_positive", 0) or 0)
    neg = int(query_summary.get("total_negative", 0) or 0)

    if total <= 0 and (pos + neg) > 0:
        total = pos + neg

    return total, pos, neg



def make_strategy(total, pos, neg):
    """根据总评论和好差比，返回爬取阶段，更新评论目标数。"""
    # 1. 评论总数小于目标数，直接全量爬取。
    if 0 < total < TARGET_COMMENT_LIMIT:
        return ["all"], total, {"all": total}
    # 2. 评论总数超过目标数，且好评远多于差评，优先爬取差评，补足负样本。
    if total >= TARGET_COMMENT_LIMIT and neg > 0 and pos / neg > RATIO_THRESHOLD:
        neg_target = min(neg, NEGATIVE_MAX_LIMIT)
        pos_target = max(0, TARGET_COMMENT_LIMIT - neg_target)
        return ["negative", "positive"], TARGET_COMMENT_LIMIT, {"negative": neg_target,
                                                                "positive": TARGET_COMMENT_LIMIT}
    total_target = min(TARGET_COMMENT_LIMIT, total) if total > 0 else TARGET_COMMENT_LIMIT
    return ["all"], total_target, {"all": total_target}


def crawl_game(appid, game_df, idx):
    """单个游戏爬取逻辑：断点续抓，写文件，进度回写。"""
    # 初始化输出文件名和已存在的评论数
    out_csv = f"steam_review_{appid}.csv"
    existing = 0
    if os.path.exists(out_csv):
        existing = len(pd.read_csv(out_csv, dtype=str, keep_default_na=False))

    stage, cursor = parse_checkpoint(str(game_df.at[idx, "checkpoint"]))
    total, pos, neg = get_review_summary(appid)

    stage_order, target_total, stage_target = make_strategy(total, pos, neg)

    # 记录应该采集的 negative 目标数（stage_target 中的 negative）
    negative_target = stage_target.get("negative", 0)
    game_df.at[idx, "negative_count"] = negative_target

    game_df.at[idx, "total_comments"] = existing
    save_progress(game_df, GAME_ID_FILE)

    if existing >= target_total > 0:
        game_df.at[idx, "completed"] = "yes"
        game_df.at[idx, "checkpoint"] = ""
        save_progress(game_df, GAME_ID_FILE)
        print(f"[{appid}] 已达到目标，标记完成。")
        return

    # 按照阶段顺序爬取，直到达到目标或完成所有阶段
    for now_stage in stage_order:
        if existing >= target_total:
            break
        # 不是当前阶段断点，就从头开始
        if now_stage != stage:
            cursor = "*"

        stage_begin = existing
        page_target = stage_target.get(now_stage, 0)
        while existing <= stage_target[now_stage]:
            url = f"https://store.steampowered.com/appreviews/{appid}?json=1"
            params = {
                "cursor": cursor,
                "filter": now_stage,
                "language": "english",
                "day_range": 9999,    # 或 9999
                "num_per_page": 100,
                "purchase_type": "all",
            }
            try:
                r = session.get(url, params=params, timeout=12)
                d = r.json()
            except Exception as e:
                print(f"[{appid}] 网络异常：{e}，写入断点并退出。")
                game_df.at[idx, "completed"] = "no"
                game_df.at[idx, "checkpoint"] = f"stage={now_stage};cursor={cursor}"
                save_progress(game_df, GAME_ID_FILE)
                return

            if d.get("success") != 1 or not d.get("reviews"):
                print(f"[{appid}] 阶段 {now_stage} 无更多评论，跳出阶段。")
                break

            records = []
            for rev in d.get("reviews", []):
                records.append({
                    "game_name": game_df.at[idx, "game_name"] or "",
                    "appid": appid,
                    "recommended": "positive" if rev.get("voted_up") else "negative",
                    "review": rev.get("review", "").strip(),
                    "votes_up": rev.get("votes_up", 0),
                    "votes_funny": rev.get("votes_funny", 0),
                    "weighted_vote_score": rev.get("weighted_vote_score", 0.5),
                })

            if not records:
                break

            append_header = not os.path.exists(out_csv) or os.path.getsize(out_csv) == 0
            pd.DataFrame(records).to_csv(out_csv, mode="a", index=False, header=append_header, encoding="utf-8-sig")
            existing += len(records)

            cursor = d.get("cursor", cursor) or cursor
            game_df.at[idx, "checkpoint"] = f"stage={now_stage};cursor={cursor}"
            game_df.at[idx, "total_comments"] = existing
            game_df.at[idx, "completed"] = "no"
            save_progress(game_df, GAME_ID_FILE)

            print(f"[{appid}] 阶段={now_stage} 已抓取={existing}/{target_total}，断点={game_df.at[idx, 'checkpoint']}")
            time.sleep(SLEEP_SECS)

            # 只按本阶段目标判断
            if existing >= page_target:
                break

    game_df.at[idx, "completed"] = "yes"
    game_df.at[idx, "checkpoint"] = ""
    game_df.at[idx, "total_comments"] = existing
    save_progress(game_df, GAME_ID_FILE)
    print(f"[{appid}] 爬取完成，最终评论数={existing}。")


if __name__ == "__main__":
    game_list = load_game_list(GAME_ID_FILE)
    for idx, row in game_list.iterrows():
        appid = str(row["appid"]).strip()
        if not appid:
            continue
        if str(row["completed"]).strip().lower() == "yes":
            print(f"[{appid}] 已完成，跳过。")
            continue
        crawl_game(appid, game_list, idx)
    print("所有游戏处理完成。")
