# Recommendation_System
A simple Python recommendation pipeline for chapter and book suggestions based on user reading history.

## What it does

- Recommends the next chapter in books a user is currently reading
- Suggests new books to start based on the user's genre/tag profile and global popularity
- Handles cold-start users by recommending the most popular books

## Files

- `recommendation_system.py`: main recommendation script
- `chapters.csv`: chapter metadata with `chapter_id`, `chapter_sequence_no`, `book_id`, and genre tags
- `interactions.csv`: user interactions with chapters (`user_id`, `chapter_id`, `book_id`)
- `requirements.txt`: Python dependency list

## Setup

Use the local virtual environment in this folder:

```powershell
cd C:\Recommendation
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If the virtual environment is not already created, use:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

Run the recommendation script with a user ID:

```powershell
.\.venv\Scripts\python.exe recommendation_system.py --user user_123456
```

If no user ID is provided, the script will choose a sample user from the interactions dataset.

## Recommendation approach

1. Load chapter and interaction data
2. Build per-book metadata and popularity scores
3. Build per-user reading profiles:
   - last chapter reached per book
   - aggregated tag counts from chapters read
4. Recommend next unread chapters for in-progress books
5. Recommend new books using a weighted score of popularity and tag similarity

## Notes

- `chapter_sequence_no` is used to determine the next chapter in each book
- Tag similarity is computed using the user's consumed chapter tags
- Cold-start users receive top popular book recommendations

## Trade-offs and Simplifications

- Sequential book progress is inferred only from the last chapter read per book, not from full session or timing data.
- User profiles are based on aggregated chapter tags, so author/book style nuances and reading order within tags are simplified.
- New book recommendations combine popularity and tag overlap; no advanced collaborative filtering or deep learning model is used.
- Cold-start handling is limited to globally popular books rather than a personalized brand-new-user model.
- No explicit handling for implicit feedback strength, recency, or content drift over time.

## Example

```powershell
.\.venv\Scripts\python.exe recommendation_system.py --user user_2378720
```
