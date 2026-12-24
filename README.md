# Restaurant ratings, recommendations and cuisine classification

**Anishka Sharma · Machine Learning Internship · Cognifyz Technologies**

**⭐ If you found this project useful, consider giving it a star!**

I explored three questions using 9,551 restaurant listings across 141 cities. How closely can a tree predict ratings? Which restaurants fit a diner's preferences? Can a model infer a restaurant's full cuisine list?

## Internship notebooks

| Notebook | Approach | Result |
| --- | --- | --- |
| [Rating prediction](01_rating_prediction.ipynb) | Decision tree regression | RMSE 0.2393, R² 0.9749. Rating-derived inputs inflated this score. |
| [Restaurant recommendations](02_restaurant_recommendations.ipynb) | Filter by city, cuisine substring and price tier, then sort by rating and votes | New Delhi, North Indian, tier 3 returns the top 10 of 339 matches. |
| [Cuisine classification](03_cuisine_classification.ipynb) | Random forest with 100 trees | 18.32% exact match on 1,911 test rows, as recorded in the submitted notebook. |

The supervised tasks use an 80/20 random split with seed 42. The notebooks retain the internship approach, with cleaned formatting, literal cuisine search and compatibility fixes. They fill nine missing cuisine values with the mode and encode categories before splitting. A future version should fit preprocessing on training rows only and exclude missing target labels.

## Follow-up experiment · What made rating prediction look so accurate?

Rating text and colour reveal the rating band. To isolate their impact, [evaluate.py](evaluate.py) compares depth-6 trees on identical splits within each sample. The comparison uses latitude, longitude, price range and votes. The diagnostic tree adds the two rating labels. Both trees differ from the original unrestricted tree.

| Rated restaurants only · 1,481 test rows | RMSE in stars ↓ | R² ↑ |
| --- | ---: | ---: |
| Predict training mean | 0.5561 | −0.0001 |
| Tree with four features | 0.3646 | 0.5701 |
| Tree with rating labels included for diagnosis | 0.1991 | 0.8719 |

**The four-feature tree lowered RMSE by 34.4% against the mean baseline.** Adding rating labels made the task artificially easy. Another 2,148 listings were marked “Not rated”. Including these rows changes the task because votes help distinguish unrated listings. See [all six comparisons](results/ratings.csv). Votes are known only after customers interact with a listing, so this experiment does not test newly opened restaurants.

## Why cuisine classification was difficult

The classifier treats each complete cuisine string as one category. Predicting “North Indian” for “North Indian, Chinese” earns no partial credit. Of 1,825 categories, 1,278 occur once. In a follow-up check, 300 test rows had categories absent from training. Always predicting the most frequent training label scored 10.68%, versus the submitted forest's 18.32%.

A useful next experiment would predict individual cuisines as multiple labels, remove restaurant IDs and compare micro and macro F1 on unseen restaurant chains.

## Run locally

Use Python 3.12 from the repository root.

```bash
python -m pip install -r requirements.txt
python evaluate.py
```

The script writes results/ratings.csv and prints cuisine diagnostics. To explore the original tasks, open the notebooks in VS Code with Jupyter support or install JupyterLab and select the same Python environment. Run cells in order. The random forest may require several GB of RAM.

**Data** · Dataset.csv is the restaurant dataset supplied for the internship. Costs are in local currencies. The recommendation tool uses price tiers and makes no currency conversion.

**⭐ If you found this project useful, consider giving it a star!**
