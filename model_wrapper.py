from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.model_selection import GridSearchCV, cross_validate
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import  GradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier, RandomForestClassifier

    
def evaluate_models(models, data_train, data_test, target_train, target_test, cv=5):
    """
    Fits and evaluates a list of models with preprocessing pipeline.
    Applies SMOTE only for KNN to handle imbalanced data.
    """
    numerical_columns_selector = make_column_selector(dtype_exclude='category')
    categorical_columns_selector = make_column_selector(dtype_include='category')
    
    numerical_columns = numerical_columns_selector(data_train)
    categorical_columns = categorical_columns_selector(data_train)
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("onehot", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
            ("standard_scaler", StandardScaler(), numerical_columns)
        ]
    )
    
    for model in models:
        if isinstance(model, (KNeighborsClassifier, GradientBoostingClassifier, AdaBoostClassifier, RandomForestClassifier,BaggingClassifier)):
            # KNN gets SMOTE
            pipeline = ImbPipeline(steps=[
                ('preprocessor', preprocessor),
                ('smote', SMOTE(random_state=42)),
                ('model', model)
            ])
        else:
            # Other models don't need SMOTE
            pipeline = ImbPipeline(steps=[
                ('preprocessor', preprocessor),
                ('model', model)
            ])
        
        result = cross_validate(
            pipeline, 
            data_train, target_train, 
            cv=cv, 
            scoring=['accuracy', 'precision_macro', 'recall_macro']
        )
        
        pipeline.fit(data_train, target_train)
        test_score = pipeline.score(data_test, target_test)
        
        print(f"\nModel: {model.__class__.__name__}")
        print(f"  Mean CV accuracy ({cv}-fold): {result['test_accuracy'].mean():.3f}")
        print(f"  Mean CV precision: {result['test_precision_macro'].mean():.3f}")
        print(f"  Mean CV recall: {result['test_recall_macro'].mean():.3f}")
        print(f"  Final test set score: {test_score:.3f}")



def tuned_models_with_hyperparameters(models, param_grids, data_train, data_test, target_train, target_test, cv=5):
    """
    Fits and tunes a list of models with preprocessing and GridSearchCV.
    Reports best parameters, CV scores, and test score.
    """

    best_models = {}     
    cv_scores = {}   
    numerical_columns_selector = make_column_selector(dtype_exclude='category')
    categorical_columns_selector = make_column_selector(dtype_include='category')
    
    numerical_columns = numerical_columns_selector(data_train)
    categorical_columns = categorical_columns_selector(data_train)
    
    preprocessor = ColumnTransformer([
        ("onehot", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ("standard_scaler", StandardScaler(), numerical_columns)
    ])
    
    for model in models:
        model_name = model.__class__.__name__
        print(f"\n Tuning {model_name}")
        
        if isinstance(model, (KNeighborsClassifier, GradientBoostingClassifier, AdaBoostClassifier, RandomForestClassifier,BaggingClassifier)):
            pipeline = ImbPipeline([
                ('preprocessor', preprocessor),
                ('smote', SMOTE(random_state=42)),
                ('model', model)
            ])

        else:
            pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('model', model)
            ])
            
        param_grid = param_grids.get(model_name, {})
        if not param_grid:
            print(f"  No parameter grid defined for {model_name}. Skipping tuning.")
            continue
        
        grid_search = GridSearchCV(
            pipeline,
            param_grid,
            cv=cv,
            scoring='accuracy',
            n_jobs=-1
        )
        grid_search.fit(data_train, target_train)
        
        best_pipeline = grid_search.best_estimator_
        best_params = grid_search.best_params_
        
        print(f"  Best parameters: {best_params}")
        
        cv_results = cross_validate(
            best_pipeline,
            data_train,
            target_train,
            cv=cv,
            scoring=['accuracy', 'precision_macro', 'recall_macro']
        )
        
        best_pipeline.fit(data_train, target_train)
        test_score = best_pipeline.score(data_test, target_test)
        
        mean_cv_accuracy = cv_results['test_accuracy'].mean()
        
        print(f"  Mean CV accuracy ({cv}-fold): {mean_cv_accuracy:.3f}")
        print(f"  Mean CV precision: {cv_results['test_precision_macro'].mean():.3f}")
        print(f"  Mean CV recall: {cv_results['test_recall_macro'].mean():.3f}")
        print(f"  Final test set score: {test_score:.3f}")

        best_models[model_name] = best_pipeline
        cv_scores[model_name] = mean_cv_accuracy
    
    if cv_scores:
        best_name = max(cv_scores, key=cv_scores.get)
        worst_name = min(cv_scores, key=cv_scores.get)
        
        best_model = (best_name, best_models[best_name])
        worst_model = (worst_name, best_models[worst_name])
        
        print(f"\n Best model: {best_name} (Mean CV Accuracy: {cv_scores[best_name]:.3f})")
        print(f" Worst model: {worst_name} (Mean CV Accuracy: {cv_scores[worst_name]:.3f})")
    else:
        best_model = None
        worst_model = None
        print("\n No models were successfully tuned.")
    
    return {
        'best_model': best_model,
        'worst_model': worst_model,
        'all_models': best_models
    }