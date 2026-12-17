import sys
sys.argv = sys.argv[:1]

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from similarity import df, X_tfidf

S = cosine_similarity(X_tfidf)

# Upper triangle excludes diagonal and avoids counting pairs twice.
i, j = np.where(np.triu(S >= 0.9, k=1))

print(f"\nNear-duplicate pairs (cos >= 0.9): {len(i)}")

shown = 0
for a, b in zip(i, j):
    if df.loc[a, "category"] != df.loc[b, "category"]:
        print(
            f"  {S[a, b]:.3f} [{df.loc[a, 'category']}] "
            f"{df.loc[a, 'text'][:70]}"
        )
        print(
            f"        [{df.loc[b, 'category']}] "
            f"{df.loc[b, 'text'][:70]}"
        )
        shown += 1
        if shown == 3:
            break

if shown == 0:
    print("No cross-category near-duplicate examples found.")
