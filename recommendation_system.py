
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
INTERACTIONS_PATH = DATA_DIR / "interactions.csv"
CHAPTERS_PATH = DATA_DIR / "chapters.csv"


def load_data():
    """Load chapters and interactions data from CSV files."""
    chapters = pd.read_csv(
        CHAPTERS_PATH, usecols=["chapter_id", "chapter_sequence_no", "book_id", "tags"]
    )
    chapters["tag_list"] = (
        chapters["tags"]
        .fillna("")
        .apply(lambda value: [tag.strip() for tag in value.split("|") if tag.strip()])
    )
    interactions = pd.read_csv(
        INTERACTIONS_PATH, usecols=["user_id", "chapter_id", "book_id"]
    )
    return chapters, interactions


def build_book_metadata(chapters: pd.DataFrame):
    """Build book metadata with total chapters, chapter IDs, and tags."""
    chapters = chapters.copy()
    chapters["tag_list"] = (
        chapters["tags"]
        .fillna("")
        .apply(lambda value: [tag.strip() for tag in value.split("|") if tag.strip()])
    )

    book_chapters = chapters.groupby("book_id").agg(
        total_chapters=("chapter_sequence_no", "max"),
        chapter_ids=("chapter_id", lambda ids: list(ids)),
        tags=(
            "tag_list",
            lambda tag_lists: sorted({tag for tags in tag_lists for tag in tags}),
        ),
    )

    book_chapters["chapter_ids"] = book_chapters["chapter_ids"].apply(
        lambda ids: sorted(ids)
    )
    return book_chapters


def build_popularity(interactions: pd.DataFrame):
    """Calculate the popularity of each book based on the number of unique users."""
    book_popularity = (
        interactions.groupby("book_id")["user_id"].nunique().rename("popularity")
    )
    return book_popularity


def build_user_profiles(interactions: pd.DataFrame, chapters: pd.DataFrame):
    """Build user profiles with their books, tags, and reading progress."""
    chapter_tags = chapters.set_index("chapter_id")["tag_list"].to_dict()
    chapter_sequence = chapters.set_index("chapter_id")["chapter_sequence_no"].to_dict()

    users = defaultdict(
        lambda: {
            "books": defaultdict(int),
            "tags": Counter(),
            "unique_books": set(),
        }
    )

    for user_id, chapter_id, book_id in interactions.itertuples(index=False):
        seq_no = chapter_sequence.get(chapter_id, 0)
        users[user_id]["books"][book_id] = max(users[user_id]["books"][book_id], seq_no)
        users[user_id]["unique_books"].add(book_id)
        for tag in chapter_tags.get(chapter_id, []):
            users[user_id]["tags"][tag] += 1

    return users


def recommend_next_chapters(
    user_id: str,
    user_profiles: dict,
    book_metadata: pd.DataFrame,
    chapters: pd.DataFrame,
    top_k: int = 5,
):
    """Recommend the next chapters for a user based on their reading progress."""
    if user_id not in user_profiles:
        return []

    progress = user_profiles[user_id]["books"]
    chapter_lookup = chapters.set_index(["book_id", "chapter_sequence_no"])[
        "chapter_id"
    ].to_dict()

    candidates = []
    for book_id, last_seq in progress.items():
        if book_id not in book_metadata.index:
            continue
        total = book_metadata.at[book_id, "total_chapters"]
        if last_seq < total:
            next_seq = last_seq + 1
            next_chapter_id = chapter_lookup.get((book_id, next_seq))
            if next_chapter_id is not None:
                candidates.append((book_id, next_chapter_id, next_seq))

    return candidates[:top_k]


def tag_similarity(user_tags: Counter, book_tags: list) -> float:
    """Calculate the similarity between user tags and book tags."""
    if not user_tags or not book_tags:
        return 0.0
    return sum(user_tags[tag] for tag in book_tags) / sum(user_tags.values())


def calculate_book_score(book_id, row, user_tags, book_popularity, alpha, beta):
    """Calculate recommendation score for a book."""
    popularity = book_popularity.get(book_id, 0)
    similarity = tag_similarity(user_tags, row["tags"])
    score = alpha * popularity + beta * similarity
    return score


def recommend_new_books(
    user_id: str,
    user_profiles: dict,
    book_metadata: pd.DataFrame,
    book_popularity: pd.Series,
    top_k: int = 10,
):
    """Recommend new books for a user based on popularity and tag similarity.

    Args:
        user_id: The user ID to recommend for.
        user_profiles: Dictionary of user profiles with their reading history.
        book_metadata: DataFrame containing book metadata.
        book_popularity: Series with book popularity scores.
        top_k: Number of recommendations to return.

    Returns:
        List of book recommendations with scores and tags.
    """
    alpha, beta = 0.6, 0.4
    user_profile = user_profiles.get(user_id)
    if user_profile is None or not user_profile["unique_books"]:
        popular = book_popularity.sort_values(ascending=False).head(top_k)
        return [
            {
                "book_id": int(book_id),
                "score": float(score),
                "tags": book_metadata.at[book_id, "tags"],
            }
            for book_id, score in popular.items()
        ]

    user_tags = user_profile["tags"]
    started_books = user_profile["unique_books"]

    candidates = []
    for book_id, row in book_metadata.iterrows():
        if book_id in started_books:
            continue
        score = calculate_book_score(
            book_id, row, user_tags, book_popularity, alpha, beta
        )
        candidates.append((book_id, score, row["tags"]))

    candidates.sort(key=lambda item: item[1], reverse=True)
    return [
        {"book_id": int(book_id), "score": float(score), "tags": tags}
        for book_id, score, tags in candidates[:top_k]
    ]


def print_recommendations(
    user_id: str,
    user_profiles: dict,
    book_metadata: pd.DataFrame,
    book_popularity: pd.Series,
    chapters: pd.DataFrame,
):
    """Print chapter and book recommendations for a user."""
    print(f"\n Recommendations for {user_id}")
    next_chapters = recommend_next_chapters(
        user_id, user_profiles, book_metadata, chapters
    )
    if next_chapters:
        print("Next chapters in current books:")
        for book_id, chapter_id, seq in next_chapters:
            print(f"  book={book_id}, next_chapter={chapter_id}, sequence={seq}")
    else:
        print("  No in-progress books with a next chapter.")

    new_books = recommend_new_books(
        user_id, user_profiles, book_metadata, book_popularity
    )
    print("New book recommendations:")
    for rec in new_books:
        print(f"  book={rec['book_id']}, score={rec['score']:.4f}, tags={rec['tags']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Simple chapter/book recommendation pipeline."
    )
    parser.add_argument(
        "--user", type=str, default=None, help="User ID to recommend for"
    )
    args = parser.parse_args()

    chapters, interactions = load_data()
    book_metadata = build_book_metadata(chapters)
    book_popularity = build_popularity(interactions)
    user_profiles = build_user_profiles(interactions, chapters)

    if args.user is None:
        sample_user = next(iter(user_profiles.keys()))
        print(f"No user provided, recommending for sample user {sample_user}")
        args.user = sample_user

    print_recommendations(
        args.user, user_profiles, book_metadata, book_popularity, chapters
    )
