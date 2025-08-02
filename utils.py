import seaborn as sns
import matplotlib.pyplot as plt  # <- FIXED HERE

def drop_outliers_iqr(df, factor=1.5):
    df_clean = df.copy()
    
    for col in ['age', 'avg_glucose_level', 'bmi']:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - factor * IQR
        upper_bound = Q3 + factor * IQR
        
        before = len(df_clean)
        df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
        after = len(df_clean)
        print(f"{col}: removed {before - after} outliers")
    
    return df_clean

def plot_box_outlier(df):
    sns.set(style="whitegrid", palette="Set2")

    x_col = 'stroke'
    plot_cols = ['age', 'avg_glucose_level', 'bmi']

    ncols = 2
    nrows = 2

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(16, 12))
    axes = axes.flatten()

    for i, col in enumerate(plot_cols[:nrows * ncols]):
        sns.boxplot(x=x_col, y=col, data=df, ax=axes[i], linewidth=1.5, fliersize=3, boxprops=dict(alpha=0.7))
        sns.stripplot(x=x_col, y=col, data=df, ax=axes[i], color='black', size=2, alpha=0.3, jitter=True)
        axes[i].set_title(f'{col} by {x_col}', fontsize=14)
        axes[i].set_xlabel(x_col, fontsize=12)
        axes[i].set_ylabel(col, fontsize=12)
        axes[i].tick_params(axis='x', labelrotation=0)

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    
    plt.show()
