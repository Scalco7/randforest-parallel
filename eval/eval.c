#include <stdio.h>
#include <stdlib.h>
#include "eval.h"
#include "../utils/log.h"
#include <pthread.h>

#define NUM_THREADS 4

typedef struct
{
    double **data;
    const RandomForestParameters *params;
    const struct dim *csv_dim;
    const size_t k_folds;
} thread_common;

typedef struct
{
    int tid;
    unsigned int seed;
    const thread_common *common;
} thread_data;

void *cross_validate_fold(void *arg)
{
    thread_data *args = (thread_data *)arg;

    int tid = args->tid;
    unsigned int seed = args->seed;
    double **data = args->common->data;
    const RandomForestParameters *params = args->common->params;
    const struct dim *csv_dim = args->common->csv_dim;
    const size_t k_folds = args->common->k_folds;

    double *sumAccuracy = (double *)malloc(sizeof(double));
    *sumAccuracy = 0;

    size_t rows = csv_dim->rows;
    size_t cols = csv_dim->cols;
    size_t rowsPerFold = rows / k_folds;

    for (size_t foldIdx = tid; foldIdx < k_folds; foldIdx += NUM_THREADS)
    {
        size_t train_rows = rows - rowsPerFold;
        double **train_data = malloc(train_rows * sizeof(double *));
        size_t train_idx = 0;
        size_t test_start = foldIdx * rowsPerFold;
        size_t test_end = test_start + rowsPerFold;

        // IMP: Remove IF that runs 28 times doing nothing
        for (size_t i = 0; i < test_start; ++i)
        {
            train_data[train_idx++] = data[i];
        }
        for (size_t i = test_end; i < rows; ++i)
        {
            train_data[train_idx++] = data[i];
        }

        struct dim train_dim = {train_rows, cols};
        const ModelContext ctx = {
            .testingFoldIdx = foldIdx,
            .rowsPerFold = rowsPerFold,
            .seed = tid+seed};
        // Train on training data only
        const DecisionTreeNode **random_forest = train_model(
            train_data,
            params,
            &train_dim,
            &ctx);
        // Evaluate on the test fold (still using the full data array for eval_model, which uses ctx to select test rows)
        const double accuracy = eval_model(
            random_forest,
            data,
            params,
            csv_dim,
            &ctx);

        *sumAccuracy += accuracy;
        free_random_forest(&random_forest, params->n_estimators);
        free(train_data);

        // printf("[THREAD %d] fold: %lu - accuracy: %f\n", tid, foldIdx, accuracy);
    }

    // printf("[THREAD %d] sum: %f\n", tid, *sumAccuracy);

    pthread_exit((void *)sumAccuracy);
}

void hyperparameter_search(double **data, struct dim *csv_dim, unsigned int seed)
{
    // Init the options for number of trees to: 10, 100, 1000.
    size_t n = 3;

    size_t *estimators = malloc(sizeof(size_t) * n);
    estimators[0] = 10;
    estimators[1] = 50;
    estimators[2] = 100;

    // Init the options for the max depth for a tree to: 3, 7, 10.
    size_t *max_depths = malloc(sizeof(size_t) * n);
    max_depths[0] = 3;
    max_depths[1] = 7;
    max_depths[2] = 10;

    // Defaults based on SKLearn's defaults / hand picked in order to compare performance
    // with the same parameters.
    size_t max_features = 3;
    size_t min_samples_leaf = 2;

    // Number of folds for cross validation.
    size_t k_folds = 5;

    // Best params computed from running the hyperparameter search.
    size_t best_n_estimators = -1;
    double best_accuracy = -1;

    for (size_t i = 0; i < n; ++i)
    {
        size_t n_estimators = estimators[i]; /* Number of trees in the forest. */

        for (size_t j = 0; j < n; ++j)
        {
            size_t max_depth = max_depths[j];

            RandomForestParameters params = {
                .n_estimators = n_estimators,
                .max_depth = max_depth,
                .min_samples_leaf = min_samples_leaf,
                .max_features = max_features};

            log_if_level(0, "[hyperparameter search] testing params:\n  n_estimators: %ld\n  max_depth: %ld\n  min_samples_leaf: %ld\n  max_features: %ld\n",
                         params.n_estimators,
                         params.max_depth,
                         params.min_samples_leaf,
                         params.max_features);

            double cv_accuracy = cross_validate(data,
                                                &params,
                                                csv_dim,
                                                k_folds,
                                                seed);

            log_if_level(0, "[hyperparameter search] cross validation accuracy: %f%% (%ld%%)\n",
                         (cv_accuracy * 100),
                         (long)(cv_accuracy * 100));

            // Update best accuracy and best parameters found so far from the hyperparameter search.
            if (cv_accuracy > best_accuracy)
            {
                best_accuracy = cv_accuracy;
                best_n_estimators = n_estimators;
            }
        }
    }

    // Free auxillary buffers.
    free(estimators);
    free(max_depths);

    printf("[hyperparameter search] run complete\n  best_accuracy: %f\n  best_n_estimators (trees): %ld\n",
           best_accuracy, best_n_estimators);
}

double eval_model(const DecisionTreeNode **random_forest,
                  double **data,
                  const RandomForestParameters *params,
                  const struct dim *csv_dim,
                  const ModelContext *ctx)
{
    // Keeping track of how many predictions have been correct. Accuracy can be
    // computed with 'num_correct' / 'rowsPerFold' (or how many predictions we make).
    long num_correct = 0;

    // Since we are evaluating the model on a single fold (to control overfitting), we start
    // iterating the rows for which we are getting predictions at an offset that can be computed
    // as 'testingFoldIdx * rowsPerFold' and make predictions for 'rowsPerFold' number of rows
    size_t row_id_offset = ctx->testingFoldIdx * ctx->rowsPerFold;
    for (size_t row_id = row_id_offset; row_id < row_id_offset + ctx->rowsPerFold; ++row_id)
    {
        int prediction = predict_model(&random_forest,
                                       params->n_estimators,
                                       data[row_id]);
        int ground_truth = (int)data[row_id][csv_dim->cols - 1];

        log_if_level(1, "majority vote:  %ld |  ground truth: %d\n",
                     prediction, ground_truth);

        // if (log_level > 1)
        //     printf("majority vote: %d | %d ground truth\n", prediction, ground_truth);

        if (prediction == ground_truth)
            ++num_correct;
    }
    return (double)num_correct / (double)ctx->rowsPerFold;
}

double cross_validate(double **data,
                      const RandomForestParameters *params,
                      const struct dim *csv_dim,
                      const size_t k_folds,
                      unsigned int seed)
{
    double sumAccuracy = 0;

    pthread_t threads[NUM_THREADS];
    thread_data threads_data[NUM_THREADS];
    long t;
    void *status;

    thread_common common_data = {
        .data = data,
        .params = params,
        .csv_dim = csv_dim,
        .k_folds = k_folds,
    };

    for (t = 0; t < NUM_THREADS; t++)
    {
        threads_data[t].tid = t;
        threads_data[t].seed = seed;
        threads_data[t].common = &common_data;

        pthread_create(&threads[t], NULL, cross_validate_fold, (void *)&threads_data[t]);
    }

    /* Wait for the other threads */
    for (t = 0; t < NUM_THREADS; t++)
    {
        pthread_join(threads[t], &status);
        sumAccuracy += *(double *)status;
        free(status);
    }

    return sumAccuracy / k_folds;
}
