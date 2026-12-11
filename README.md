# HiMCM-19431: What Makes a City Great for a High Schooler?
## Submission for Team#19431 to HiMCM2026

 
We built a model that ranks the 100 most populous U.S. cities for high school students, accounting for both their *preferences* (what they value) and their *constraints* (what their family can afford).
 
## Indicators
 We organized 20 indicators from the U.S. Census Bureau, FBI Crime Data Explorer, City Health Dashboard, EPA, and NCES into four dimensions: intellectual and educational vitality, economic viability and opportunity, safety and health, and quality of life. We screened them with a correlation matrix and Principal Component Analysis (PCA). Indicator $E_G$ (K--12 enrollment) correlated with $E_C$ (college enrollment) at $-0.98$ and was removed as redundant. Several indicators cross-loaded, but we kept them because the dimensions are conceptually intertwined and pairwise correlations were low. Each dimension score is the simple average of its normalized indicators.
 
## Constraints
 We defined the *Total Financial Burden Index* (TFB), the average of rent burden and min--max normalized cost of living. We built a separate city dataset for each of three household income levels (10th, 50th, and 90th percentiles) and excluded cities with $\mathrm{TFB} > 0.8$ as financially unsuitable.
 
## Preferences
Three student profiles (general, academically-oriented, career-oriented) were represented by ranking the four dimensions by priority. The general profile follows a national survey of community priorities that places safety first. Rankings were converted to weights with the Rank Order Centroid (ROC) method, which gives $w = (0.521,\ 0.271,\ 0.146,\ 0.063)$ for four ranked dimensions. ROC reflects human judgment in comparison to alternative methods such as ENTROPY which reflect data variance.
 
## Ranking
 We aggregated the weighted dimension scores with the Technique for Order Preference by Similarity to Ideal Solution (TOPSIS), which favors cities close to the ideal solution and far from the worst. This yields nine rankings (3 income levels $\times$ 3 profiles).
 
## Results
- *General and academic students*: Pittsburgh ranks first at the 10th-percentile income level, and Boston ranks first at the 50th and 90th. Madison, Pittsburgh, and Buffalo appear in the top 10 of nearly every ranking.
- *Career-oriented students*: Madison ranks first at all three income levels, followed by Chesapeake. Frisco and Boston also place in the top four at higher incomes.
- *Effect of income*: Affordability reshapes the lowest-income lists (e.g., Scottsdale, Mesa, and El Paso appear), while the 50th- and 90th-percentile lists are identical.
 
## Sensitivity
 In a one-at-a-time analysis, we modified each indicator by $\pm 5\%$ and $\pm 10\%$. At $\pm 10\%$, 14 of 19 indicators kept a Spearman correlation of at least $0.996$ with the baseline ranking, and the top-10 set was largely unchanged. Individual cities are more sensitive: a uniform $5\%$ improvement raised a city's rank by about 30 places on average, so mid-ranked cities are fragile while top cities are stable.
 
## Conclusion
Our PCA--ROC--TOPSIS framework is transparent, adaptable to new profiles, and robust to moderate data error. It is limited to large U.S. cities, substitutes state-level data where city data were unavailable, and does not capture the quality of individual schools.
 
**Keywords**: PCA, Rank Order Centroid, TOPSIS, Total Financial Burden Index, sensitivity analysis