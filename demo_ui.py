"""
Giao diện demo: Chọn user_id -> xem bài đã nghe -> Gợi ý thêm bài hát.
Chạy: streamlit run demo_ui.py
"""
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# --- Load dữ liệu và build model (cache để không load lại mỗi lần) ---
@st.cache_data
def load_and_build():
    count_df = pd.read_csv('count_data.csv')
    song_df = pd.read_csv('song_data.csv')
    song_df_clean = song_df.drop_duplicates(subset='song_id')
    df = pd.merge(count_df, song_df_clean, on='song_id', how='left')
    df['title'] = df['title'].fillna('Unknown Song')
    df['Artist_name'] = df['Artist_name'].fillna('Unknown Artist')
    df['Release'] = df['Release'].fillna('Unknown Album')

    user_counts = df['user_id'].value_counts()
    song_counts = df['song_id'].value_counts()
    df_final = df[df['user_id'].isin(user_counts[user_counts >= 3].index)]
    df_final = df_final[df_final['song_id'].isin(song_counts[song_counts >= 3].index)]

    song_meta = df_final[['song_id', 'title', 'Artist_name']].drop_duplicates('song_id').set_index('song_id')
    user_item_matrix = df_final.pivot_table(index='user_id', columns='song_id', values='play_count').fillna(0)
    user_sim = cosine_similarity(user_item_matrix)
    user_sim_df = pd.DataFrame(user_sim, index=user_item_matrix.index, columns=user_item_matrix.index)

    item_user_matrix = df_final.pivot_table(index='song_id', columns='user_id', values='play_count').fillna(0)
    item_sim = cosine_similarity(item_user_matrix)
    item_sim_df = pd.DataFrame(item_sim, index=item_user_matrix.index, columns=item_user_matrix.index)

    return df_final, song_meta, user_item_matrix, user_sim_df, item_user_matrix, item_sim_df


def recommend_user_user(target_user, matrix, sim_df, song_meta, n=10):
    if target_user not in sim_df.index:
        return None
    similar_users = sim_df[target_user].sort_values(ascending=False).index[1 : n + 6]
    heard = matrix.loc[target_user]
    unheard_song_ids = heard[heard == 0].index.tolist()
    if not unheard_song_ids:
        return pd.DataFrame(columns=['song_id', 'title', 'Artist_name', 'score'])
    scores = matrix.loc[similar_users, unheard_song_ids].mean(axis=0).sort_values(ascending=False).head(n)
    out = pd.DataFrame({'song_id': scores.index, 'score': scores.values})
    out = out.merge(song_meta, left_on='song_id', right_index=True, how='left')[['song_id', 'title', 'Artist_name', 'score']]
    return out.reset_index(drop=True)


def recommend_item_item(target_user, matrix, item_sim_df, song_meta, n=10):
    if target_user not in matrix.columns:
        return None
    user_row = matrix[target_user]
    heard_song_ids = user_row[user_row > 0].index.tolist()
    unheard_song_ids = user_row[user_row == 0].index.tolist()
    if not heard_song_ids or not unheard_song_ids:
        return pd.DataFrame(columns=['song_id', 'title', 'Artist_name', 'score'])
    scores = {}
    for s in unheard_song_ids:
        scores[s] = sum(item_sim_df.loc[s, h] * user_row[h] for h in heard_song_ids if h in item_sim_df.index)
    top = sorted(scores.items(), key=lambda x: -x[1])[:n]
    out = pd.DataFrame(top, columns=['song_id', 'score'])
    out = out.merge(song_meta, left_on='song_id', right_index=True, how='left')[['song_id', 'title', 'Artist_name', 'score']]
    return out.reset_index(drop=True)


def get_recommendations_for_user(user_id, n=10, method='user_user',
    df_final=None, song_meta=None, user_item_matrix=None, user_sim_df=None,
    item_user_matrix=None, item_sim_df=None):
    if method == 'user_user':
        return recommend_user_user(user_id, user_item_matrix, user_sim_df, song_meta, n=n)
    if method == 'item_item':
        return recommend_item_item(user_id, item_user_matrix, item_sim_df, song_meta, n=n)
    return None


# --- Giao diện Streamlit ---
st.set_page_config(page_title="Gợi ý nhạc theo lịch sử nghe", layout="centered")
st.title("🎵 Demo gợi ý bài hát theo lịch sử nghe")

with st.spinner("Đang tải dữ liệu và xây dựng mô hình..."):
    df_final, song_meta, user_item_matrix, user_sim_df, item_user_matrix, item_sim_df = load_and_build()

user_ids = sorted(df_final['user_id'].unique())
user_id = st.selectbox(
    "**Chọn User ID**",
    options=user_ids,
    index=0,
    help="Chọn một người dùng để xem bài đã nghe và gợi ý thêm.",
)

# Danh sách bài đã nghe
listened = df_final[df_final['user_id'] == user_id][['title', 'Artist_name', 'play_count']].drop_duplicates()
listened = listened.sort_values('play_count', ascending=False).reset_index(drop=True)
st.subheader("📋 Bài hát người này đã nghe")
if listened.empty:
    st.info("User này chưa có lịch sử nghe trong dữ liệu đã lọc.")
else:
    st.dataframe(listened, use_container_width=True, hide_index=True)

st.subheader("➕ Gợi ý thêm bài hát")
n_songs = st.slider("Số bài gợi ý", min_value=5, max_value=30, value=10)
method = st.radio("Cách gợi ý", ["User-User (user tương đồng)", "Item-Item (bài tương tự)"], horizontal=True)
method_key = "user_user" if "User-User" in method else "item_item"

if st.button("🎧 Gợi ý thêm bài hát", type="primary"):
    rec = get_recommendations_for_user(
        user_id, n=n_songs, method=method_key,
        df_final=df_final, song_meta=song_meta,
        user_item_matrix=user_item_matrix, user_sim_df=user_sim_df,
        item_user_matrix=item_user_matrix, item_sim_df=item_sim_df,
    )
    if rec is not None and not rec.empty:
        st.success(f"Gợi ý {len(rec)} bài (chỉ bài chưa nghe):")
        display = rec[['title', 'Artist_name', 'score']].copy()
        display.columns = ['Bài hát', 'Nghệ sĩ', 'Điểm gợi ý']
        st.dataframe(display, use_container_width=True, hide_index=True)
    else:
        st.warning("Không có gợi ý (user không tồn tại hoặc đã nghe hết bài trong dữ liệu).")
