#ifndef eval_h
#define eval_h

#include "../model/forest.h"
#include "../model/tree.h"
#include "../utils/data.h"
#include "../utils/log.h"
#include "../utils/utils.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct ThreadCommon ThreadCommon;
typedef struct ThreadData ThreadData;

struct ThreadCommon {
  double **data;
  const RandomForestParameters *params;
  const struct dim *csv_dim;
  const size_t k_folds;
  int num_of_threads;
};

struct ThreadData {
  int tid;
  unsigned int seed;
  const ThreadCommon *common;
};

/*
Runs a hyperparameter search across a number of pre-defined parameters for the
random forest model and reports the best parameters. Calls 'cross_validate' on
each parameter configuration to get the cross validation accuracy for each
set-up. Can be adjusted to run across as many parameters as needed.
*/
void hyperparameter_search(double **data, struct dim *csv_dim,
                           unsigned int seed, int num_of_threads);

double eval_model(const DecisionTreeNode **random_forest, double **data,
                  const RandomForestParameters *params,
                  const struct dim *csv_dim, const ModelContext *ctx);

/*
Runs k-fold cross validation on the 'data' and returns the accuracy. In the
process builds up a random forest model for each iteration and evaluates on a
separate test fold.
*/
double cross_validate(double **data, const RandomForestParameters *params,
                      const struct dim *csv_dim, const size_t k_folds,
                      unsigned int seed, int num_of_threads);
#endif // eval_h
