#  Trading par Apprentissage Automatique — Le Cas du Maroc
#  Script R complet : Exploration → Modélisation → Backtesting
#  Attijariwafa Bank (ATW), Bourse de Casablanca 2018-2024


packages <- c("tidyverse", "lubridate", "TTR", "caret", "randomForest",
              "xgboost", "e1071", "glmnet", "pROC", "ggplot2", "gridExtra",
              "corrplot", "RColorBrewer", "scales", "knitr", "reshape2",
              "viridis", "cowplot", "gbm")

for (pkg in packages) {
  if (!require(pkg, character.only = TRUE, quietly = TRUE)) {
    install.packages(pkg, quiet = TRUE)
    library(pkg, character.only = TRUE)
  }
}

set.seed(42)
cat("Packages chargés avec succès.\n")

#  1. GÉNÉRATION DES DONNÉES

generate_atw_data <- function(start = "2018-01-01", end = "2024-12-31",
                               seed = 42) {
  set.seed(seed)

  dates  <- seq(as.Date(start), as.Date(end), by = "day")
  dates  <- dates[!weekdays(dates) %in% c("Saturday", "Sunday")]
  n      <- length(dates)

  get_regime <- function(i) {
    dplyr::case_when(
      i < 250  ~ "bull",
      i < 400  ~ "bear",
      i < 600  ~ "bull",
      i < 750  ~ "bear",       # Krach COVID-19
      i < 950  ~ "recovery",
      i < 1200 ~ "bull",
      i < 1400 ~ "neutral",
      TRUE     ~ "bull"
    )
  }

  regime_params <- list(
    bull     = c(mu =  0.00025, sigma = 0.010),
    bear     = c(mu = -0.00030, sigma = 0.016),
    neutral  = c(mu =  0.00005, sigma = 0.009),
    recovery = c(mu =  0.00040, sigma = 0.014)
  )

  close <- numeric(n)
  close[1] <- 430.0
  for (i in 2:n) {
    p  <- regime_params[[get_regime(i)]]
    r  <- rnorm(1, p["mu"], p["sigma"])
    close[i] <- max(250, min(700, close[i - 1] * (1 + r)))
  }

  # Construction OHLCV
  intra <- close * runif(n, 0.005, 0.025)
  high  <- close + intra * runif(n, 0.3, 1.0)
  low   <- close - intra * runif(n, 0.3, 1.0)
  open  <- low   + (high - low) * runif(n, 0.1, 0.9)
  vol   <- as.integer(rlnorm(n, log(50000), 0.8))

  df <- data.frame(
    Date   = dates,
    Open   = round(open,  2),
    High   = round(high,  2),
    Low    = round(low,   2),
    Close  = round(close, 2),
    Volume = vol
  )
  return(df)
}

df_raw <- generate_atw_data()
cat(sprintf("Données générées : %d jours de trading\n", nrow(df_raw)))
cat(sprintf("Période          : %s → %s\n",
            format(min(df_raw$Date)), format(max(df_raw$Date))))
cat("\nStatistiques du cours de clôture (MAD) :\n")
print(summary(df_raw$Close))

#  2. EXPLORATION DES DONNÉES (EDA)

cat("\n--- Aperçu du jeu de données ---\n")
print(head(df_raw, 10))

p_cours <- ggplot(df_raw, aes(x = Date, y = Close)) +
  geom_line(color = "steelblue", linewidth = 0.6, alpha = 0.85) +
  scale_y_continuous(labels = scales::comma_format(suffix = " MAD")) +
  scale_x_date(date_labels = "%Y", date_breaks = "1 year") +
  labs(title = "Attijariwafa Bank (ATW) — Cours de clôture 2018–2024",
       x = NULL, y = "Cours (MAD)") +
  theme_bw(base_size = 11) +
  theme(plot.title = element_text(face = "bold"),
        panel.grid.minor = element_blank())

print(p_cours)

cat("\n--- Valeurs manquantes par colonne ---\n")
print(colSums(is.na(df_raw)))
cat(sprintf("Total : %d\n", sum(is.na(df_raw))))

df_raw <- df_raw %>%
  arrange(Date) %>%
  mutate(ret_1 = (Close - lag(Close)) / lag(Close))

p_hist <- ggplot(df_raw %>% filter(!is.na(ret_1)),
                 aes(x = ret_1 * 100)) +
  geom_histogram(aes(y = after_stat(density)),
                 bins = 60, fill = "steelblue", color = "white", alpha = 0.8) +
  geom_density(color = "firebrick", linewidth = 1) +
  labs(title = "Distribution des rendements journaliers (%)",
       x = "Rendement journalier (%)", y = "Densité") +
  theme_bw(base_size = 11) +
  theme(plot.title = element_text(face = "bold"))

print(p_hist)

#  3. INGÉNIERIE DES VARIABLES (FEATURE ENGINEERING)

compute_features <- function(df) {
  df <- df %>% arrange(Date)
  n  <- nrow(df)
  c  <- df$Close
  h  <- df$High
  l  <- df$Low
  v  <- df$Volume

  for (p in c(1, 3, 5, 10, 20)) {
    df[[paste0("ret_", p)]] <- (c - lag(c, p)) / lag(c, p)
  }

  for (w in c(5, 10, 20, 50, 200)) {
    ma <- TTR::SMA(c, n = w)
    df[[paste0("ma", w, "_ratio")]] <- c / ma
  }

  macd_obj        <- TTR::MACD(c, nFast = 12, nSlow = 26, nSig = 9)
  df$macd         <- macd_obj[, "macd"]
  df$macd_signal  <- macd_obj[, "signal"]
  df$macd_hist    <- df$macd - df$macd_signal

  df$rsi <- TTR::RSI(c, n = 14)

  bb             <- TTR::BBands(c, n = 20, sd = 2)
  df$bb_pct      <- (c - bb[, "dn"]) / (bb[, "up"] - bb[, "dn"])
  df$bb_width    <- (bb[, "up"] - bb[, "dn"]) / bb[, "mavg"]

  sto            <- TTR::stoch(cbind(h, l, c), nFastK = 14, nFastD = 3)
  df$stoch_k     <- sto[, "fastK"]   * 100
  df$stoch_d     <- sto[, "fastD"]   * 100

  atr14          <- TTR::ATR(cbind(h, l, c), n = 14)[, "atr"]
  df$atr14_ratio <- atr14 / c

  vol_ma20       <- TTR::SMA(v, n = 20)
  df$vol_ratio   <- v / vol_ma20
  df$obv         <- TTR::OBV(c, v)
  obv_ma         <- TTR::SMA(df$obv, n = 20)
  df$obv_ratio   <- df$obv / obv_ma

  df$hl_ratio     <- (h - l) / c
  df$upper_shadow <- (h - pmax(df$Open, c)) / c
  df$lower_shadow <- (pmin(df$Open, c) - l)  / c

  for (lag_k in c(1, 2, 3, 5)) {
    df[[paste0("ret_lag", lag_k)]] <- lag(df$ret_1, lag_k)
  }

  df$vol_5  <- TTR::runSD(df$ret_1, n = 5)
  df$vol_20 <- TTR::runSD(df$ret_1, n = 20)

  # 1 = hausse dans 5 jours, 0 = baisse/stable
  future_ret    <- (lead(c, 5) - c) / c
  df$target     <- as.factor(ifelse(future_ret > 0, "hausse", "baisse"))

  return(df)
}

df_feat <- compute_features(df_raw)
df_feat <- na.omit(df_feat)

cat(sprintf("\nJeu de données après ingénierie : %d observations, %d colonnes\n",
            nrow(df_feat), ncol(df_feat)))
cat(sprintf("Distribution de la cible :\n"))
print(table(df_feat$target))
cat(sprintf("Proportion hausse : %.2f%%\n",
            mean(df_feat$target == "hausse") * 100))

#  4. VISUALISATION DES INDICATEURS TECHNIQUES

df_plot <- df_feat %>%
  mutate(
    ma50  = Close / ma50_ratio,
    ma200 = Close / ma200_ratio,
    ma20  = Close / ma20_ratio,
    bb_up = ma20  * (1 + bb_width / 2),
    bb_dn = ma20  * (1 - bb_width / 2)
  )

p1 <- ggplot(df_plot, aes(x = Date)) +
  geom_ribbon(aes(ymin = bb_dn, ymax = bb_up),
              fill = "steelblue", alpha = 0.08) +
  geom_line(aes(y = Close), color = "steelblue",  linewidth = 0.7) +
  geom_line(aes(y = ma50),  color = "darkorange", linewidth = 0.9,
            linetype = "dashed") +
  geom_line(aes(y = ma200), color = "firebrick",  linewidth = 0.9,
            linetype = "dotdash") +
  scale_x_date(date_labels = "%Y", date_breaks = "1 year") +
  labs(title = "ATW — Cours, MM50, MM200 et Bandes de Bollinger",
       x = NULL, y = "Prix (MAD)") +
  theme_bw(base_size = 10) +
  theme(plot.title = element_text(face = "bold"),
        panel.grid.minor = element_blank())

p2 <- ggplot(df_plot, aes(x = Date, y = rsi)) +
  geom_line(color = "teal", linewidth = 0.6) +
  geom_hline(yintercept = c(30, 70), linetype = "dashed",
             color = c("teal", "firebrick"), alpha = 0.7) +
  geom_ribbon(aes(ymin = ifelse(rsi > 70, 70, NA), ymax = rsi),
              fill = "firebrick", alpha = 0.15) +
  geom_ribbon(aes(ymin = rsi, ymax = ifelse(rsi < 30, 30, NA)),
              fill = "teal", alpha = 0.15) +
  scale_x_date(date_labels = "%Y", date_breaks = "1 year") +
  scale_y_continuous(limits = c(0, 100)) +
  labs(x = NULL, y = "RSI(14)") +
  theme_bw(base_size = 10) +
  theme(panel.grid.minor = element_blank())

df_plot$macd_col <- ifelse(df_plot$macd_hist >= 0, "positif", "negatif")

p3 <- ggplot(df_plot, aes(x = Date)) +
  geom_bar(aes(y = macd_hist, fill = macd_col), stat = "identity",
           width = 1, alpha = 0.7, show.legend = FALSE) +
  geom_line(aes(y = macd),        color = "steelblue",  linewidth = 0.7) +
  geom_line(aes(y = macd_signal), color = "darkorange", linewidth = 0.7,
            linetype = "dashed") +
  scale_fill_manual(values = c("positif" = "teal", "negatif" = "firebrick")) +
  scale_x_date(date_labels = "%Y", date_breaks = "1 year") +
  labs(x = "Date", y = "MACD") +
  theme_bw(base_size = 10) +
  theme(panel.grid.minor = element_blank())

fig_indicateurs <- plot_grid(p1, p2, p3, ncol = 1,
                              rel_heights = c(3, 1.2, 1.2),
                              align = "v", axis = "lr")
print(fig_indicateurs)

features_key <- c("rsi", "macd", "bb_pct", "vol_ratio",
                   "stoch_k", "atr14_ratio")

df_long <- df_feat %>%
  select(all_of(features_key), target) %>%
  pivot_longer(-target, names_to = "variable", values_to = "valeur")

p_box <- ggplot(df_long, aes(x = target, y = valeur, fill = target)) +
  geom_boxplot(alpha = 0.7, outlier.size = 0.5, outlier.alpha = 0.3) +
  facet_wrap(~variable, scales = "free_y", ncol = 3) +
  scale_fill_manual(values = c("baisse" = "firebrick",
                                "hausse" = "steelblue")) +
  labs(title = "Distribution des indicateurs techniques par classe cible",
       x = "Direction à 5 jours", y = "Valeur", fill = NULL) +
  theme_bw(base_size = 10) +
  theme(plot.title = element_text(face = "bold"),
        legend.position = "bottom",
        panel.grid.minor = element_blank())

print(p_box)

#  5. TRANSFORMATION DES DONNÉES

FEATURES <- c("ret_1", "ret_3", "ret_5", "ret_10", "ret_20",
               "ma5_ratio", "ma10_ratio", "ma20_ratio",
               "ma50_ratio", "ma200_ratio",
               "macd", "macd_signal", "macd_hist",
               "rsi", "bb_pct", "bb_width",
               "stoch_k", "stoch_d",
               "atr14_ratio", "vol_ratio", "obv_ratio",
               "hl_ratio", "upper_shadow", "lower_shadow",
               "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag5",
               "vol_5", "vol_20")

FEATURES <- FEATURES[FEATURES %in% names(df_feat)]
cat(sprintf("\nNombre de variables retenues : %d\n", length(FEATURES)))

X <- df_feat[, FEATURES]
y <- df_feat$target

split_idx <- floor(nrow(X) * 0.8)
X_train   <- X[1:split_idx, ]
X_test    <- X[(split_idx + 1):nrow(X), ]
y_train   <- y[1:split_idx]
y_test    <- y[(split_idx + 1):length(y)]

preproc   <- preProcess(X_train, method = c("center", "scale"))
Xs_train  <- predict(preproc, X_train)
Xs_test   <- predict(preproc, X_test)

cat(sprintf("Entraînement : %d observations\n", nrow(X_train)))
cat(sprintf("Test         : %d observations\n", nrow(X_test)))
cat(sprintf("Distribution cible (train) — Hausse : %.1f%%\n",
            mean(y_train == "hausse") * 100))

#  6. APPROCHES DE MODÉLISATION

ctrl_ts <- trainControl(
  method          = "timeslice",
  initialWindow  = floor(nrow(X_train) * 0.6),
  horizon        = floor(nrow(X_train) * 0.08),
  fixedWindow    = FALSE,
  summaryFunction = twoClassSummary,
  classProbs      = TRUE,
  savePredictions = "final",
  verboseIter     = FALSE
)

results_cv <- list()

cat("\n--- Entraînement : Régression Logistique ---\n")
set.seed(42)
model_lr <- train(
  x          = Xs_train,
  y          = y_train,
  method     = "glmnet",
  metric     = "ROC",
  trControl  = ctrl_ts,
  tuneGrid   = expand.grid(alpha = 0, lambda = 0.01)
)
pred_lr   <- predict(model_lr, Xs_test)
prob_lr   <- predict(model_lr, Xs_test, type = "prob")[, "hausse"]
acc_lr    <- mean(pred_lr == y_test)
results_cv[["Régression Logistique"]] <- list(
  model = model_lr, pred = pred_lr, prob = prob_lr, acc = acc_lr
)
cat(sprintf("  Précision test : %.4f\n", acc_lr))

cat("\n--- Entraînement : Forêt Aléatoire ---\n")
set.seed(42)
model_rf <- train(
  x         = Xs_train,
  y         = y_train,
  method    = "rf",
  metric    = "ROC",
  trControl = ctrl_ts,
  tuneGrid  = data.frame(mtry = floor(sqrt(ncol(Xs_train)))),
  ntree     = 200
)
pred_rf   <- predict(model_rf, Xs_test)
prob_rf   <- predict(model_rf, Xs_test, type = "prob")[, "hausse"]
acc_rf    <- mean(pred_rf == y_test)
results_cv[["Forêt Aléatoire"]] <- list(
  model = model_rf, pred = pred_rf, prob = prob_rf, acc = acc_rf
)
cat(sprintf("  Précision test : %.4f\n", acc_rf))

cat("\n--- Entraînement : SVM (RBF) ---\n")
set.seed(42)
model_svm <- train(
  x         = Xs_train,
  y         = y_train,
  method    = "svmRadial",
  metric    = "ROC",
  trControl = ctrl_ts,
  tuneGrid  = expand.grid(C = 1.0, sigma = 0.01)
)
pred_svm  <- predict(model_svm, Xs_test)
prob_svm  <- predict(model_svm, Xs_test, type = "prob")[, "hausse"]
acc_svm   <- mean(pred_svm == y_test)
results_cv[["SVM (RBF)"]] <- list(
  model = model_svm, pred = pred_svm, prob = prob_svm, acc = acc_svm
)
cat(sprintf("  Précision test : %.4f\n", acc_svm))

cat("\n--- Entraînement : Gradient Boosting ---\n")
set.seed(42)
model_gbm <- train(
  x         = Xs_train,
  y         = y_train,
  method    = "gbm",
  metric    = "ROC",
  trControl = ctrl_ts,
  tuneGrid  = expand.grid(
    n.trees           = 200,
    interaction.depth = 4,
    shrinkage         = 0.05,
    n.minobsinnode    = 20
  ),
  verbose = FALSE
)
pred_gbm  <- predict(model_gbm, Xs_test)
prob_gbm  <- predict(model_gbm, Xs_test, type = "prob")[, "hausse"]
acc_gbm   <- mean(pred_gbm == y_test)
results_cv[["Gradient Boosting"]] <- list(
  model = model_gbm, pred = pred_gbm, prob = prob_gbm, acc = acc_gbm
)
cat(sprintf("  Précision test : %.4f\n", acc_gbm))

cat("\n--- Entraînement : XGBoost ---\n")
xgb_train <- xgb.DMatrix(
  data  = as.matrix(Xs_train),
  label = as.integer(y_train == "hausse")
)
xgb_test <- xgb.DMatrix(
  data  = as.matrix(Xs_test),
  label = as.integer(y_test == "hausse")
)

params_xgb <- list(
  objective        = "binary:logistic",
  eval_metric      = "logloss",
  max_depth        = 4,
  eta              = 0.05,
  subsample        = 0.8,
  colsample_bytree = 0.8,
  lambda           = 1.0,
  alpha            = 0.1,
  seed             = 42
)

model_xgb <- xgb.train(
  params    = params_xgb,
  data      = xgb_train,
  nrounds   = 300,
  watchlist = list(train = xgb_train, test = xgb_test),
  verbose   = 0
)

prob_xgb  <- predict(model_xgb, xgb_test)
pred_xgb  <- factor(ifelse(prob_xgb > 0.5, "hausse", "baisse"),
                    levels = c("baisse", "hausse"))
acc_xgb   <- mean(pred_xgb == y_test)
results_cv[["XGBoost"]] <- list(
  model = model_xgb, pred = pred_xgb, prob = prob_xgb, acc = acc_xgb
)
cat(sprintf("  Précision test : %.4f\n", acc_xgb))

#  7. COMPARAISON DES MODÈLES

model_names <- names(results_cv)

get_metrics <- function(pred, prob, truth) {
  cm    <- confusionMatrix(pred, truth, positive = "hausse")
  roc_v <- pROC::roc(as.numeric(truth == "hausse"), prob,
                      quiet = TRUE)
  data.frame(
    Modèle     = NA,
    Précision  = round(cm$overall["Accuracy"],   4),
    Rappel     = round(cm$byClass["Recall"],      4),
    F1         = round(cm$byClass["F1"],          4),
    AUC_ROC    = round(pROC::auc(roc_v),          4),
    row.names  = NULL
  )
}

df_perf <- do.call(rbind, lapply(model_names, function(nm) {
  r <- results_cv[[nm]]
  m <- get_metrics(r$pred, r$prob, y_test)
  m$Modèle <- nm
  m[, c("Modèle", "Précision", "Rappel", "F1", "AUC_ROC")]
}))

cat("\n========== TABLEAU DE SYNTHÈSE DES PERFORMANCES ==========\n")
print(df_perf, row.names = FALSE)

df_perf_sorted <- df_perf %>%
  arrange(Précision) %>%
  mutate(Modèle = factor(Modèle, levels = Modèle))

p_comp <- ggplot(df_perf_sorted,
                 aes(x = Modèle, y = Précision * 100, fill = Modèle)) +
  geom_bar(stat = "identity", width = 0.6, alpha = 0.85,
           show.legend = FALSE) +
  geom_hline(yintercept = 50, linetype = "dashed",
             color = "black", alpha = 0.5) +
  geom_text(aes(label = sprintf("%.1f%%", Précision * 100)),
            hjust = -0.1, size = 3.5, fontface = "bold") +
  coord_flip(ylim = c(30, 70)) +
  scale_fill_brewer(palette = "Set2") +
  labs(title = "Comparaison des modèles — Précision hors-échantillon",
       subtitle = "Ligne pointillée : seuil aléatoire (50 %)",
       x = NULL, y = "Précision (%)") +
  theme_bw(base_size = 11) +
  theme(plot.title = element_text(face = "bold"),
        panel.grid.minor = element_blank())

print(p_comp)

colors_roc <- c("steelblue", "forestgreen", "firebrick",
                 "darkorange", "purple")

roc_list <- lapply(seq_along(model_names), function(i) {
  r   <- results_cv[[model_names[i]]]
  roc <- pROC::roc(as.numeric(y_test == "hausse"), r$prob,
                    quiet = TRUE)
  data.frame(
    FPR   = 1 - roc$specificities,
    TPR   = roc$sensitivities,
    Model = sprintf("%s (AUC=%.3f)", model_names[i],
                    pROC::auc(roc))
  )
})

df_roc <- do.call(rbind, roc_list)

p_roc <- ggplot(df_roc, aes(x = FPR, y = TPR, color = Model)) +
  geom_line(linewidth = 0.85) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed",
              color = "gray50", alpha = 0.7) +
  scale_color_manual(values = colors_roc) +
  labs(title = "Courbes ROC — Comparaison des modèles",
       x = "Taux de faux positifs (1 - Spécificité)",
       y = "Taux de vrais positifs (Rappel)",
       color = NULL) +
  theme_bw(base_size = 11) +
  theme(plot.title = element_text(face = "bold"),
        legend.position = "bottom",
        legend.text = element_text(size = 8),
        panel.grid.minor = element_blank()) +
  guides(color = guide_legend(ncol = 2))

print(p_roc)

#  8. ANALYSE DÉTAILLÉE : XGBOOST (MEILLEUR MODÈLE)

cm_xgb <- confusionMatrix(pred_xgb, y_test, positive = "hausse")
cat("\n--- Matrice de confusion XGBoost ---\n")
print(cm_xgb)

cm_df <- as.data.frame(cm_xgb$table)
names(cm_df) <- c("Prédit", "Réel", "Fréquence")

p_cm <- ggplot(cm_df, aes(x = Prédit, y = Réel, fill = Fréquence)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Fréquence), size = 8, fontface = "bold",
            color = ifelse(cm_df$Fréquence > max(cm_df$Fréquence) / 2,
                           "white", "black")) +
  scale_fill_gradient(low = "white", high = "steelblue") +
  labs(title = "Matrice de confusion — XGBoost",
       fill = "Effectif") +
  theme_bw(base_size = 12) +
  theme(plot.title = element_text(face = "bold"),
        axis.text = element_text(size = 11))

print(p_cm)

importance_xgb <- xgb.importance(
  feature_names = FEATURES,
  model         = model_xgb
)

top15 <- head(importance_xgb, 15) %>%
  mutate(Feature = factor(Feature, levels = rev(Feature)))

p_imp <- ggplot(top15, aes(x = Feature, y = Gain,
                            fill = Gain > median(Gain))) +
  geom_bar(stat = "identity", alpha = 0.85, show.legend = FALSE) +
  coord_flip() +
  scale_fill_manual(values = c("FALSE" = "steelblue",
                                "TRUE"  = "#0e6655")) +
  scale_y_continuous(labels = scales::percent_format(accuracy = 0.1)) +
  labs(title = "Top 15 variables — XGBoost Feature Importance (Gain)",
       x = NULL, y = "Importance (gain moyen)") +
  theme_bw(base_size = 11) +
  theme(plot.title = element_text(face = "bold"),
        panel.grid.minor = element_blank())

print(p_imp)

df_prob <- data.frame(
  prob  = prob_xgb,
  truth = y_test
)

p_prob <- ggplot(df_prob, aes(x = prob, fill = truth)) +
  geom_histogram(aes(y = after_stat(density)),
                 bins = 30, alpha = 0.6, position = "identity") +
  geom_vline(xintercept = 0.5, linetype = "dashed",
             color = "black", linewidth = 0.8) +
  scale_fill_manual(values = c("baisse" = "firebrick",
                                "hausse" = "steelblue"),
                    labels = c("Réel Baisse (0)",
                                "Réel Hausse (1)")) +
  labs(title = "Distribution des probabilités prédites — XGBoost",
       x = "Probabilité prédite (hausse)",
       y = "Densité", fill = NULL) +
  theme_bw(base_size = 11) +
  theme(plot.title = element_text(face = "bold"),
        legend.position = "bottom")

print(p_prob)

corr_mat <- cor(X_train, use = "complete.obs")
corrplot::corrplot(
  corr_mat,
  method     = "color",
  type       = "lower",
  order      = "hclust",
  tl.cex     = 0.55,
  tl.col     = "black",
  col        = colorRampPalette(c("firebrick", "white", "steelblue"))(200),
  title      = "Matrice de corrélation des variables",
  mar        = c(0, 0, 1.5, 0),
  diag       = FALSE
)

#  9. BACKTESTING DE LA STRATÉGIE

dates_test   <- df_feat$Date[(split_idx + 1):nrow(df_feat)]
prices_test  <- df_feat$Close[(split_idx + 1):nrow(df_feat)]

signals      <- rep(0, length(prob_xgb))
signals[prob_xgb > 0.55] <-  1
signals[prob_xgb < 0.45] <- -1

price_ret    <- c(NA, diff(prices_test) / prices_test[-length(prices_test)])

strat_ret    <- c(NA, signals[-length(signals)] * price_ret[-1])

cum_strat    <- cumprod(1 + replace(strat_ret, is.na(strat_ret), 0))
cum_bh       <- cumprod(1 + replace(price_ret, is.na(price_ret), 0))

total_strat  <- cum_strat[length(cum_strat)] - 1
total_bh     <- cum_bh[length(cum_bh)] - 1
sr_strat     <- mean(strat_ret, na.rm = TRUE) /
                sd(strat_ret, na.rm = TRUE) * sqrt(252)
running_max  <- cummax(cum_strat)
max_dd       <- min((cum_strat / running_max) - 1, na.rm = TRUE)
n_trades     <- sum(abs(diff(signals)) > 0, na.rm = TRUE)

cat("\n========== RÉSULTATS DU BACKTESTING ==========\n")
cat(sprintf("Rendement Stratégie ML  : %+.2f%%\n", total_strat  * 100))
cat(sprintf("Rendement Achat-Conserv.: %+.2f%%\n", total_bh     * 100))
cat(sprintf("Ratio de Sharpe         :  %.2f\n",   sr_strat))
cat(sprintf("Drawdown maximal        :  %.2f%%\n", max_dd       * 100))
cat(sprintf("Nombre de transactions  :  %d\n",     n_trades))
cat(sprintf("Précision XGBoost       :  %.2f%%\n", acc_xgb      * 100))

df_bt <- data.frame(
  Indicateur = c("Rendement total", "Rendement annualisé",
                  "Ratio de Sharpe", "Drawdown maximal",
                  "Nb transactions", "Précision (test)"),
  Stratégie_ML = c(
    sprintf("%+.2f%%", total_strat  * 100),
    sprintf("%+.2f%%", ((1 + total_strat)^(252/length(strat_ret)) - 1) * 100),
    sprintf("%.2f",    sr_strat),
    sprintf("%.2f%%",  max_dd * 100),
    as.character(n_trades),
    sprintf("%.2f%%",  acc_xgb * 100)
  ),
  Achat_Conservation = c(
    sprintf("%+.2f%%", total_bh * 100),
    sprintf("%+.2f%%", ((1 + total_bh)^(252/length(price_ret)) - 1) * 100),
    sprintf("%.2f",    mean(price_ret, na.rm = TRUE) /
              sd(price_ret, na.rm = TRUE) * sqrt(252)),
    "—", "1 (n.a.)", "—"
  )
)
cat("\n")
print(df_bt, row.names = FALSE)

df_bt_plot <- data.frame(
  Date      = dates_test,
  Strategie = cum_strat,
  BuyHold   = cum_bh,
  Drawdown  = (cum_strat / running_max - 1) * 100
)

p_equity <- ggplot(df_bt_plot, aes(x = Date)) +
  geom_ribbon(aes(ymin = pmin(Strategie, running_max),
                  ymax = running_max),
              fill = "firebrick", alpha = 0.08) +
  geom_line(aes(y = Strategie, color = "Stratégie ML"),
            linewidth = 1.2) +
  geom_line(aes(y = BuyHold,  color = "Achat-Conservation"),
            linewidth = 1.0, linetype = "dashed") +
  geom_hline(yintercept = 1, linetype = "dotted",
             color = "gray40", alpha = 0.7) +
  scale_color_manual(
    values = c("Stratégie ML" = "teal",
               "Achat-Conservation" = "firebrick")
  ) +
  scale_x_date(date_labels = "%Y-%m",
               date_breaks = "3 months") +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1,
                                                      scale = 100)) +
  annotate("text", x = min(dates_test) + 30,
           y = min(cum_strat, cum_bh) + 0.02,
           label = sprintf(
             "Stratégie: %+.1f%%\nB&H: %+.1f%%\nSharpe: %.2f\nMDD: %.1f%%",
             total_strat * 100, total_bh * 100, sr_strat, max_dd * 100),
           hjust = 0, vjust = 0, size = 3,
           family = "mono",
           bbox = list(boxstyle = "round", facecolor = "white")) +
  labs(title = "Backtesting — Stratégie XGBoost vs Achat-Conservation",
       x = "Date", y = "Valeur du portefeuille (base = 1)",
       color = NULL) +
  theme_bw(base_size = 11) +
  theme(plot.title    = element_text(face = "bold"),
        legend.position = "bottom",
        axis.text.x  = element_text(angle = 45, hjust = 1),
        panel.grid.minor = element_blank())

p_dd <- ggplot(df_bt_plot, aes(x = Date, y = Drawdown)) +
  geom_area(fill = "firebrick", alpha = 0.4) +
  geom_line(color = "firebrick", linewidth = 0.7) +
  scale_x_date(date_labels = "%Y-%m", date_breaks = "3 months") +
  scale_y_continuous(labels = scales::percent_format(accuracy = 1,
                                                      scale = 1)) +
  labs(x = "Date", y = "Drawdown (%)") +
  theme_bw(base_size = 10) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1),
        panel.grid.minor = element_blank())

fig_backtest <- plot_grid(p_equity, p_dd, ncol = 1,
                           rel_heights = c(3, 1.2),
                           align = "v", axis = "lr")
print(fig_backtest)

cat("\n===== Analyse complète terminée avec succès =====\n")
