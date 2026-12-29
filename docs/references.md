# References and dataset attribution

## Dataset provenance and licence

Antonio, N., Almeida, A. and Nunes, L. (2019) ‘Hotel booking demand datasets’, *Data in Brief*, 22, pp. 41–49. https://doi.org/10.1016/j.dib.2018.11.126

Mock, T. and Bichat, A. (2020) Hotel bookings, TidyTuesday, 11 February. https://github.com/rfordatascience/tidytuesday/blob/master/data/2020/2020-02-11/readme.md

Mostipak, J. (n.d.) *Hotel Booking Demand*, Kaggle, version 1. https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

The coursework uses the Kaggle distribution of `hotel_bookings.csv` (119,390 records, 32 columns), derived from the original research data and cleaned for TidyTuesday. The supplied Kaggle metadata identifies the licence as Creative Commons Attribution 4.0 International: https://creativecommons.org/licenses/by/4.0/.

The raw file is retained unchanged. Derived data contain operational filtering, missing-value handling, engineered features, temporal partitions, simulated revenue proxies and model-generated probabilities. These modifications are documented in the notebooks. Attribution does not imply endorsement by the original authors.

## Methodological references

- Breiman, L. (2001) ‘Random forests’, *Machine Learning*, 45, pp. 5–32. https://doi.org/10.1023/A:1010933404324
- Brier, G.W. (1950) ‘Verification of forecasts expressed in terms of probability’, *Monthly Weather Review*, 78(1), pp. 1–3.
- Niculescu-Mizil, A. and Caruana, R. (2005) ‘Predicting good probabilities with supervised learning’, *Proceedings of ICML*, pp. 625–632. https://doi.org/10.1145/1102351.1102430
- Holland, J.H. (1975) *Adaptation in Natural and Artificial Systems*. University of Michigan Press.
- Goldberg, D.E. (1989) *Genetic Algorithms in Search, Optimization, and Machine Learning*. Addison-Wesley.
- Robert, C.P. and Casella, G. (2004) *Monte Carlo Statistical Methods*. 2nd edn. Springer.
- Wilson, E.B. (1927) ‘Probable inference, the law of succession, and statistical inference’, *Journal of the American Statistical Association*, 22(158), pp. 209–212. https://doi.org/10.1080/01621459.1927.10502953

These are methodological reference sources; they do not imply exact reproduction of their experiments. Consult the relevant publications before citing specific claims in the report.

## Software references

- Fortin, F.-A. et al. (2012) ‘DEAP: Evolutionary algorithms made easy’, *Journal of Machine Learning Research*, 13, pp. 2171–2175. https://jmlr.org/papers/v13/fortin12a.html
- Pedregosa, F. et al. (2011) ‘Scikit-learn: Machine learning in Python’, *Journal of Machine Learning Research*, 12, pp. 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html
- NumPy: https://numpy.org/ ; pandas: https://pandas.pydata.org/ ; SciPy: https://scipy.org/
- Matplotlib: https://matplotlib.org/ ; Jupyter: https://jupyter.org/ ; DEAP documentation: https://deap.readthedocs.io/

Exact dependency versions are recorded in the root `requirements.txt`.
