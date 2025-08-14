# ---
# Title: Comprehensive Analysis of WAR Model Critiques
# Author: Analysis of WAR Model Issues
# Date: August 2025
# ---

# 1. SETUP: LOAD LIBRARIES AND DEFINE PATHS
# -----------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 1. SETUP: LOAD LIBRARIES AND DEFINE PATHS
# ---------------------------------------------------------------------------
library(tidyverse)
library(stringr)
library(broom)
library(ggplot2)
library(texreg)
library(glmnet)
library(fastDummies)
library(caret)
library(parallel)
library(doParallel)
library(ggplot2)
library(reticulate)

gc()

# Read and preprocess data
war_data <- read.csv('war_dime_merged.csv')
war_data$state_dist     <- paste(war_data$state_name, war_data$district, sep = "_")
war_data$dem_vote_share <- 100 * war_data$dem_vote_share
war_data$dem_pres_vs <- 100 * war_data$dem_pres_vs


model_data <- dummy_cols(war_data, select_columns = "state_name")

model_data$dem_tenure_sq <- model_data$dem_tenure^2
model_data$small_state_incumbent_tenure <- as.numeric(model_data$is_small_state * model_data$dem_tenure)
model_data$small_state_incumbent        <- as.integer(model_data$small_state_incumbent_tenure > 0)

model_data$log_cf_diff = log1p(model_data$dem_total_receipts) - log1p(model_data$rep_total_receipts)
model_data$rep_inc <- as.numeric(model_data$rep_inc == 'I')
model_data$dem_inc <- as.numeric(model_data$dem_inc == 'I')
model_data$rep_inc[is.na(model_data$rep_inc)] <-0 
model_data$dem_inc[is.na(model_data$dem_inc)] <-0 

model_data <- model_data %>%
  group_by(state_dist) %>%
  mutate(dem_vote_share_lag = lag(dem_vote_share, n = 1, order_by = state_dist)) %>%
  ungroup() %>%
  as.data.frame()



# ---------------------------------------------------------------------------
# 2. Define predictors and response; build complete-case index
# ---------------------------------------------------------------------------
xvars <- c(
  "dem_inc", "rep_inc","dem_pres_vs",
  "rep_cfscore", "log_cf_diff",
  "is_small_state", "dem_tenure", "dem_tenure_sq",
  "small_state_incumbent", "small_state_incumbent_tenure",
   names(model_data)[grepl("state_name_", names(model_data))]
)
yvars <- "dem_vote_share"

cc_idx <- complete.cases(model_data[, c(yvars)]) 
x.train <- model_data[cc_idx, xvars]
y.train <- model_data[cc_idx, yvars]  # convert to numeric vector

# ---------------------------------------------------------------------------
# 3. Create custom LOCO folds by Year
# ---------------------------------------------------------------------------
cycles_all  <- model_data$Year[cc_idx]
uniq_cycles <- sort(unique(cycles_all))

index_list    <- vector("list", length(uniq_cycles))
indexOut_list <- vector("list", length(uniq_cycles))
names(index_list) <- names(indexOut_list) <- paste0("Year", uniq_cycles)

for (i in seq_along(uniq_cycles)) {
  yr <- uniq_cycles[i]
  index_list[[i]]    <- which(cycles_all != yr)
  indexOut_list[[i]] <- which(cycles_all == yr)
}

# ---------------------------------------------------------------------------
# 4. Set up parallel backend and trainControl
# ---------------------------------------------------------------------------

cores_to_use <- max(1, parallel::detectCores(logical = TRUE) - 1)
doParallel::registerDoParallel(cores = cores_to_use)

tr_ctrl <- trainControl(
  method          = "cv",
  index           = index_list,
  indexOut        = indexOut_list,
  verboseIter     = TRUE,
  allowParallel   = TRUE,
  savePredictions = "final",
  returnResamp    = "all"
)



# ---------------------------------------------------------------------------
# 6. Glmnet via caret
# ---------------------------------------------------------------------------
glmnet_fit <- train(
  x          = x.train,
  y          = y.train,
  method     = "glmnet",
  trControl  = tr_ctrl,
  tuneLength = 10,
  preProcess = c("center", "scale", "knnImpute")
)

# Extract OOS predictions for glmnet as well
glm_pred    <- glmnet_fit$pred
best_glm    <- glmnet_fit$bestTune
for (nm in names(best_glm)) {
  glm_pred <- glm_pred[glm_pred[[nm]] == best_glm[[nm]], ]
}
oos_glm_full            <- rep(NA_real_, nrow(model_data))
cc_rows                <- which(cc_idx)
oos_glm_full[cc_rows[glm_pred$rowIndex]] <- glm_pred$pred
model_data$Baseline_glm <- oos_glm_full
model_data$BG_WAR      <- model_data$dem_vote_share - model_data$Baseline_glm
with(model_data,cor(cbind(BG_WAR,GEM_WAR,war_score_dem,dem_diff),use='pairwise.complete.obs'))



# ---------------------------------------------------------------------------
# 7. Analysis
# ---------------------------------------------------------------------------


model_data$war_score_dem[is.na(model_data$BG_WAR)] <- NA
model_data$dem_diff[is.na(model_data$BG_WAR)] <- NA

model_data <- model_data %>% filter(!is.na(dem_pres_vs) & !is.na(dem_diff))

model_data$cycle = factor(model_data$Year)
with(model_data,cor(cbind(ST_WAR=war_score_dem,  BG_WAR,  GEM_WAR, dem_diff),use='pairwise.complete.obs'))


mods <- (model_data$dem_composite > quantile(model_data$dem_composite,pr=.9,na.rm=T))
progs <- (model_data$dem_composite < quantile(model_data$dem_composite,pr=.1,na.rm=T))
model_data$mods <- ifelse(mods==1,'Moderate',ifelse(progs==1,'Prog','Middle'))


with(model_data[model_data$cycle == 2024 & model_data$dem_inc == 1,],aggregate(dem_diff * 100,list(mods,cycle),mean,na.rm=T))

with(model_data[model_data$cycle == 2024 & model_data$dem_inc == 1,],aggregate(war_score_dem,list(mods,cycle),mean,na.rm=T))



##RUN BASIC MODELS 
model_data$dem_composite <- model_data$dem_composite / 2.5 # normalizing from moving from the far left to the furthest right

lm.comp.1 <- lm(war_score_dem ~ dem_composite, model_data,subset=cycle==2024)
lm.comp.2 <- lm(BG_WAR ~ dem_composite , model_data,subset=cycle==2024)
lm.comp.3 <- lm(GEM_WAR * 100 ~ dem_composite , model_data,subset=cycle==2024)
lm.comp.5 <- lm(dem_diff*100 ~ dem_composite, data = model_data,subset=cycle==2024)
lm.comp.4 <- lm(GEM_WAR * 100~ dem_composite, data = model_data,subset=cycle==2024)

print(screenreg(list(ST_WAR=lm.comp.1,BG_WAR=lm.comp.2)))


model_data$dem_composite <- model_data$dem_composite * 2.5


# Create the scatter plot with a fitted linear trend line
p <- ggplot(model_data[model_data$cycle == 2024,], aes(x = dem_composite, y = BG_WAR)) +
  geom_point(alpha = 0.5) + 
  xlim(-4,-.9) + ylim(-30,30) + 
  geom_smooth(method = "lm", se = TRUE) +
  labs(
    title = "Comparison between BG-WAR and Composite Ideology Score",
    x     = "Composite Ideology Score Ideology Score",
    y     = "BG-WAR"
  ) +
  theme_minimal()

# Save the plot to disk
ggsave(
  filename = "BGWAR_vs_dem_composite.png",
  plot     = p,
  width    = 8,
  height   = 6,
  bg       = "white"
)



p <- ggplot(model_data[model_data$cycle == 2024,], aes(x = dem_composite, y = war_score_dem)) +
  geom_point(alpha = 0.5) +
  geom_smooth(method = "lm", se = TRUE) +
  labs(
    title = "Comparison between Split Ticket WAR and Composite Ideology Score",
    x     = "Composite Ideology Score Ideology Score",
    y     = "Split Ticket WAR"
  ) +
  xlim(-4,-.9) + ylim(-30,30) + 
  theme_minimal()

# Save the plot to disk
ggsave(
  filename = "STWAR_vs_dem_composite.png",
  plot     = p,
  width    = 8,
  height   = 6,
  bg       = "white"
)




