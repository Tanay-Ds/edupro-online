# Executive Summary: EduPro Learner Intelligence

**Project:** EduPro Online Platform - Learner Segmentation & Personalization
**Lead Investigator:** Tanay Dashore  
**Date:** November 2026

## Overview

EduPro is a machine-learning demonstration for learner segmentation and course discovery. Its pipeline loads the platform's user, course, teacher, and transaction CSV files; builds learner features; generates four K-Means clusters; and ranks course recommendations in a Streamlit dashboard.

The current input contains 3,000 learner records, 60 courses, 60 teachers, and 10,000 transactions. Persona descriptions are heuristic labels assigned from cluster behavior, not independently validated learner types.

## Recommendation Method

The hybrid recommender combines course-content similarity, course enrollment affinity within learner clusters, and course ratings. Teacher ratings are associated with courses through the CourseID/TeacherID relationship present in transaction records.

The offline evaluator holds out each sampled learner's latest dated enrollment and checks whether it appears in the top five recommendations. It reports hit rate/recall at 5, precision at 5, catalog coverage, and mean recommended-course rating. Cluster assignments remain fixed during evaluation, so these results are diagnostic rather than a fully isolated end-to-end benchmark.

## Limitations

- The offline holdout is not a live experiment and does not establish causal impact.
- Engagement, retention, learner outcomes, and fairness have not been measured.
- The persona descriptions are heuristic and require validation with platform stakeholders.
- The offline evaluation should be interpreted alongside its sampling and fixed-cluster limitations.

## Dashboard

The Streamlit app provides:

1. Learner profiles and filterable course recommendations.
2. Cluster persona summaries and a 2D PCA visualization.
3. Platform and catalog charts with offline evaluation metrics.

## Next Steps

Validate recommendation quality with a temporally isolated end-to-end evaluation, then run a controlled pilot before making claims about engagement, retention, or educational outcomes.
