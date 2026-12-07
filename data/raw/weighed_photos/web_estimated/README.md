# Tarla Dalal web photos with estimated weights

This is a separate exploratory collection. It is not the scale-weighed dataset and is not part of data/raw/weighed_photos/annotations.csv.

- Source: Tarla Dalal Indian recipe calorie index, pages 1–10.
- Photos: unique source image URLs, with exact duplicate file contents removed.
- estimated_weight_g is a nominal serving estimate based on broad recipe-title categories. The source photos are not scale readings, and the website listings generally provide serving units or calories rather than cooked gram weights.
- weight_status is always estimated_not_measured; weight_basis records the category default used for each row.
- Keep these photos out of scale-ground-truth training and evaluation. Replace estimates with actual measurements before treating any row as weighed data.
- The images remain the property of their source rights holders. Review the source site's terms before redistribution or commercial use.

Category defaults used: beverage 250 g; condiment 40 g; sweet 60 g; bread/flatbread 80 g; dosa/idli/pancake 130 g; rice/grain meal 250 g; dal/curry/vegetable 200 g; snack 150 g; otherwise 150 g.
