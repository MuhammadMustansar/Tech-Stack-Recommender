"""
=====================================================================
 DecodeLabs Industrial Training Kit - Project 3
 AI Recommendation Logic: Tech Stack Recommender
=====================================================================

This script implements a Content-Based Filtering recommendation
engine following the IPO (Input -> Process -> Output) architecture
described in Project 3.

Pipeline (4 steps):
  1. Ingestion   - capture user skills (min 3 inputs)
  2. Scoring     - TF-IDF vectorization + Cosine Similarity
  3. Sorting     - rank job roles by similarity score (descending)
  4. Filtering   - truncate to Top-N (Top 3) results

Also handles the "Cold Start" problem with a Trending Fallback.
=====================================================================
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TechStackRecommender:
    def __init__(self, csv_path: str = "raw_skills.csv"):
        # ---- Step 1 setup: Load the item dataset (job roles) ----
        self.df = pd.read_csv(csv_path)
        self.df["skills"] = self.df["skills"].astype(str)

        # Normalize skill text (lowercase, strip) so that vocabulary
        # mapping between user input and item data is consistent.
        self.df["skills_clean"] = self.df["skills"].apply(self._normalize)

        # Fit TF-IDF on the job-role "documents" (their skill lists).
        # This builds the shared vocabulary space referenced in the
        # training material ("Bridging the Language Barrier").
        self.vectorizer = TfidfVectorizer(token_pattern=r"[a-zA-Z0-9\+\#\.]+")
        self.item_matrix = self.vectorizer.fit_transform(self.df["skills_clean"])

        # Pre-compute trending fallback (here: simple alphabetical /
        # could be popularity-weighted in a production system) for
        # the Cold Start scenario.
        self.trending_fallback = self.df["job_role"].head(3).tolist()

    @staticmethod
    def _normalize(text: str) -> str:
        """Lowercase + comma-to-space so multi-word skills tokenize
        the same way for both items and user input."""
        return text.replace(",", " ").lower()

    def recommend(self, user_skills: list[str], top_n: int = 3):
        """
        Run the full 4-step pipeline for a given list of user skills.
        Returns a list of (job_role, score) tuples.
        """
        # ---- Step 1: Ingestion ----
        if not user_skills or len(user_skills) < 3:
            raise ValueError(
                "Cold Start risk: please provide at least 3 skills "
                "to ensure sufficient data density for accurate matching."
            )

        user_profile = self._normalize(", ".join(user_skills))

        # Cold Start guard: if none of the user's skills exist in our
        # vocabulary at all, the vector would be all zeros -> fall
        # back to trending/popular roles instead of returning nothing.
        vocab = set(self.vectorizer.vocabulary_.keys())
        user_tokens = set(user_profile.split())
        if not (user_tokens & vocab):
            return [(role, None) for role in self.trending_fallback]

        # Transform user profile into the SAME TF-IDF vector space
        user_vector = self.vectorizer.transform([user_profile])

        # ---- Step 2: Scoring (Cosine Similarity) ----
        scores = cosine_similarity(user_vector, self.item_matrix).flatten()
        self.df["score"] = scores

        # ---- Step 3: Sorting ----
        ranked = self.df.sort_values("score", ascending=False)

        # ---- Step 4: Filtering (Top-N) ----
        top_results = ranked.head(top_n)

        return list(zip(top_results["job_role"], top_results["score"]))


def pretty_print(results, user_skills):
    print(f"\nInput skills: {user_skills}")
    print("-" * 50)
    print(f"{'Rank':<6}{'Job Role':<22}{'Match Score'}")
    print("-" * 50)
    for i, (role, score) in enumerate(results, start=1):
        score_str = "N/A (trending fallback)" if score is None else f"{score:.2%}"
        print(f"{i:<6}{role:<22}{score_str}")
    print()


if __name__ == "__main__":
    engine = TechStackRecommender("raw_skills.csv")

    # Example 1: matches the worked example from the training deck
    demo_skills = ["Python", "Cloud Computing", "Automation"]
    results = engine.recommend(demo_skills, top_n=3)
    pretty_print(results, demo_skills)

    # Example 2: a frontend-leaning profile
    demo_skills_2 = ["JavaScript", "React", "CSS"]
    results_2 = engine.recommend(demo_skills_2, top_n=3)
    pretty_print(results_2, demo_skills_2)

    # Example 3: Cold Start demonstration (unrecognized skills)
    demo_skills_3 = ["Underwater Basket Weaving", "Falconry", "Mime"]
    results_3 = engine.recommend(demo_skills_3, top_n=3)
    pretty_print(results_3, demo_skills_3)

    # Interactive mode
    print("=" * 50)
    print(" Tech Stack Recommender — Interactive Mode")
    print("=" * 50)
    raw = input("Enter at least 3 skills, comma-separated: ")
    user_input_skills = [s.strip() for s in raw.split(",") if s.strip()]
    try:
        user_results = engine.recommend(user_input_skills, top_n=3)
        pretty_print(user_results, user_input_skills)
    except ValueError as e:
        print(f"Error: {e}")
