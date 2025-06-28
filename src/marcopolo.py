import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import sqlite3
from scipy import stats
from typing import Union
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             confusion_matrix, classification_report,
                             precision_recall_curve, roc_auc_score, roc_curve)
from IPython.display import display
import warnings
warnings.filterwarnings('ignore')

class Marco:
    def __init__(self):
        """Initializer for Marco data analysis tools"""
        # This is for future improvements in Marco
        pass

    @staticmethod
    def sqlite_search_table(link=None):
        cnx=sqlite3.connect(link)
        cursorObj = cnx.cursor()
        cursorObj.execute('SELECT name from sqlite_master where type= "table"')
        print(cursorObj.fetchall())

    @staticmethod
    def load_data(method='csv', link=None, table=None):
        if method == 'csv':
            return pd.read_csv(link)
        elif method == 'sqlite3':
            conn = sqlite3.connect(link)
            df = pd.read_sql(f"SELECT * FROM {table}", conn)
            conn.close()
            return df
        else:
            raise ValueError("Method must be 'csv' or 'sqlite3'")

    @staticmethod
    def check_unique(df=None, col_list=None):
        for col in col_list:
            print(f'\nUnique Values for "{col}":')
            print(df[col].unique())

    @staticmethod
    def check_missing(df:pd.DataFrame):
        """Displays missing values in the DataFrame"""
        missing = df.isnull().sum()
        missing_percent = 100 * df.isnull().mean()

        result = pd.DataFrame({
            'Missing Count': missing,
            'Missing Percentage': missing_percent.round(2)
        })

        result = result[result['Missing Count'] > 0].sort_values(by='Missing Count', ascending=False)
        if result.empty:
            print('No missing values found in the dataset.')
        else:
            print('Missing Values Summary:')
            display(result.style.bar(subset=['Missing Percentage'], color='#5A5A5A'). format({
                'Missing Count': '{:,}',
                'Missing Percentage': '{:.2f}%'
            }))
    @staticmethod 
    def inspect(df, check='missing'):
        if check == 'missing':
            return df.isnull().sum().sort_values(ascending=False)
        elif check == 'negative':
            return df.select_dtypes(include=[np.number]).lt(0).sum().sort_values(ascending=False)
        elif check == 'duplicates':
            num_duplicates = df.duplicated().sum()
            print(f'There are {num_duplicates} duplicates.')
        else:
            raise ValueError("Check must be one of 'missing', 'negative', or 'duplicates'")
    @staticmethod
    def data_summary(df):
        summary = pd.DataFrame({
            'dtype': df.dtypes,
            'missing_values': df.isnull().sum(),
            'missing_%': df.isnull().mean().round(4) * 100,
            'unique': df.nunique()
        })

        for col in df.select_dtypes(include=[np.number]).columns:
            summary.loc[col, 'mean'] = df[col].mean()
            summary.loc[col, 'median'] = df[col].median()
            summary.loc[col, 'std'] = df[col].std()
            summary.loc[col, 'skew'] = df[col].skew()
            summary.loc[col, 'kurtosis'] = df[col].kurtosis()

        for col in df.select_dtypes(include='object').columns:
            summary.loc[col, 'mode'] = df[col].mode().iloc[0] if not df[col].mode().empty else np.nan

        return summary
    @staticmethod
    def plot_categorical_count(df, categorical_cols, figsize=(15, 10), palette='viridis', rotation = 0):
        """Create count plots for categorical features.
        
        Args:
            df (pd.DataFrame): Input dataframe
            categorical_cols (list): List of categorical column names
            figsize (tuple): Figure size (width, height) in inches
            palette (str): Seaborn color palette name
            angle (int): Rotation angle for x-tick labels (default: 45)
        """
        n_cols = 2
        n_rows = (len(categorical_cols) + 1) // n_cols
        
        plt.figure(figsize=figsize)
        for i, col in enumerate(categorical_cols, 1):
            plt.subplot(n_rows, n_cols, i)
            ax = sns.countplot(data=df, x=col, hue=col, palette=palette, legend=False)
            plt.title(f'Count of {col}', fontsize=12)
            plt.xticks(rotation=rotation)
            
            # Add count annotations
            for p in ax.patches:
                ax.annotate(f'{p.get_height():.0f}', 
                        (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='center', 
                        xytext=(0, 5), 
                        textcoords='offset points')
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_numeric_distribution(df, numeric_cols, figsize=(15, 10), bins=30, kde=True):
        """Create histplots for numeric features.
        
        Args:
            df (pd.DataFrame): Input dataframe
            numeric_cols (list): List of numeric column names
            figsize (tuple): Figure size
            bins (int): Number of bins for histogram
            kde (bool): Whether to show KDE
        """
        n_cols = 2
        n_rows = (len(numeric_cols) + 1) // n_cols
        
        plt.figure(figsize=figsize)
        for i, col in enumerate(numeric_cols, 1):
            plt.subplot(n_rows, n_cols, i)
            sns.histplot(data=df, x=col, bins=bins, kde=kde)
            plt.title(f'Distribution of {col}', fontsize=12)
            plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_boxplots(df, categorical_cols, numeric_cols, figsize=(15, 10), palette='viridis'):
        """Create boxplots for numeric features with value annotations.
        
        Args:
            df (pd.DataFrame): Input dataframe
            numeric_cols (list): List of numeric column names
            figsize (tuple): Figure size
            palette (str): Color palette
        """
        n_cols = 2
        n_rows = (len(numeric_cols) + 1) // n_cols
        
        plt.figure(figsize=figsize)
        plot_num = 1
        
        for cat_col in categorical_cols:
            for num_col in numeric_cols:
                plt.subplot(n_rows, n_cols, plot_num)
                ax = sns.boxplot(data=df, x= cat_col, y=num_col, palette=palette)
                plt.title(f'Boxplot of {num_col} by {cat_col}', fontsize=12)
                
                # Annotate median and quartiles
                quartiles = df[num_col].quantile([0.25, 0.5, 0.75]).values
                for q in quartiles:
                    ax.text(0, q, f'{q:.2f}', 
                        ha='center', va='center',
                        bbox=dict(facecolor='white', alpha=0.8),
                        fontsize=10)
                plot_num += 1
        
        plt.tight_layout()
        plt.show()
    @staticmethod 
    def countplot_against(df, col1,col2):
        plt.figure(figsize=(8,5))
        sns.countplot(data=df, x=col1, hue=col2)
        plt.xlabel(col1)
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        plt.title(f'Grouped bar chart of {col1} within {col2}')
        plt.legend(title=col2)
        plt.tight_layout()
        plt.show()
    @staticmethod
    def crosstab(df=None, main_feature=None, crosstab_list=None):
        """
        Generate stacked bar plots of normalized crosstabs between a binary main_feature (0/1)
        and each feature in crosstab_list, with custom labels for binary features.
        
        Parameters:
        - df: DataFrame
        - main_feature: str, binary feature (expected to be 0/1)
        - crosstab_list: list of str, features to cross with main_feature
        """
        if df is None or main_feature is None or crosstab_list is None:
            raise ValueError("df, main_feature, and crosstab_list must be provided")
        
        # Validate main_feature is binary (0/1)
        unique_values = df[main_feature].unique()
        if not set(unique_values).issubset({0, 1}):
            raise ValueError(f"{main_feature} must be binary (0/1)")
        
        for cat in crosstab_list:
            ct = pd.crosstab(df[main_feature], df[cat], normalize="index")
            
            # Plot with your original labeling scheme
            ax = ct.plot(kind="bar", stacked=True, figsize=(6,4))
            plt.title(f"{main_feature.replace('_', ' ')} by {cat}")
            plt.xticks([0, 1], 
                    [f"{main_feature.replace('_isna', '').title()} present",
                    f"{main_feature.replace('_isna', '').title()} missing"], 
                    rotation=0)
            plt.ylabel("Proportion")
            
            # Improved legend
            plt.legend(title=cat, bbox_to_anchor=(1.05, 1))
            plt.tight_layout()
            plt.show()

    @staticmethod
    def plot_crosstab_heatmap(df, row_var, col_var, figsize=(12, 8), cmap='Blues'):
        """
        Generate a heatmap of counts between two categorical variables using a crosstab.

        Args:
            df (pd.DataFrame): The dataframe containing the data.
            row_var (str): Column name to use as the rows in the crosstab (e.g., 'Occupation').
            col_var (str): Column name to use as the columns in the crosstab (e.g., 'Subscription Status').
            figsize (tuple): Size of the matplotlib figure.
            cmap (str): Color map for the heatmap.
        """
        ct = pd.crosstab(df[row_var], df[col_var])

        plt.figure(figsize=figsize)
        sns.heatmap(ct, annot=True, fmt="d", cmap=cmap)
        plt.xlabel(col_var)
        plt.ylabel(row_var)
        plt.title(f"Count of rows by {col_var} vs {row_var}")
        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_correlation_matrix(df, method='pearson', figsize=(12, 10), annot=True):
        """Plot correlation matrix for numeric features.
        
        Args:
            df (pd.DataFrame): Input dataframe
            method (str): Correlation method ('pearson' or 'spearman')
            figsize (tuple): Figure size
            annot (bool): Whether to annotate heatmap cells
        """
        numeric_df = df.select_dtypes(include=np.number)
        corr_matrix = numeric_df.corr(method=method)
        
        plt.figure(figsize=figsize)
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=annot, cmap='coolwarm', 
                    center=0, fmt='.2f', linewidths=.5)
        plt.title(f'{method.capitalize()} Correlation Matrix', fontsize=16)
        plt.show()
    
    @staticmethod
    def plot_bivariate_analysis(df, x_col, y_col, plot_type='scatter', figsize=(8, 6), palette='viridis', hue=None):
        """Create bivariate plots between two variables.
        
        Args:
            df (pd.DataFrame): Input dataframe
            x_col (str): Name of x-axis column
            y_col (str): Name of y-axis column
            plot_type (str): Type of plot ('scatter', 'line', 'reg', 'box')
            figsize (tuple): Figure size
            palette (str): Color palette (only works when hue is specified)
            hue (str): Optional column name for color encoding
        """
        plt.figure(figsize=figsize)
        
        # Common plot parameters
        plot_params = {
            'data': df,
            'x': x_col,
            'y': y_col,
        }
        
        if hue:
            plot_params['hue'] = hue
            plot_params['palette'] = palette
        
        try:
            if plot_type == 'scatter':
                sns.scatterplot(**plot_params)
            elif plot_type == 'line':
                sns.lineplot(**plot_params)
            elif plot_type == 'reg':
                sns.regplot(data=df, x=x_col, y=y_col, color=palette)  # regplot uses 'color'
            elif plot_type == 'box':
                sns.boxplot(**plot_params)
            else:
                raise ValueError("plot_type must be one of: 'scatter', 'line', 'reg', 'box'")
        except Exception as e:
            plt.close()
            raise ValueError(f"Plotting failed: {str(e)}")
                
        plt.title(f'{plot_type.capitalize()} plot of {x_col} vs {y_col}', fontsize=14)
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_pairplot(df, numeric_cols=None, hue=None, figsize=(10, 8)):
        """Create pairplot for numeric features.
        
        Args:
            df (pd.DataFrame): Input dataframe
            numeric_cols (list): List of numeric column names (if None, use all numeric)
            hue (str): Column name for color encoding
            figsize (tuple): Figure size
        """
        if numeric_cols is None:
            numeric_cols = df.select_dtypes(include=np.number).columns
            
        sns.set(style='ticks')
        sns.pairplot(df[numeric_cols + ([hue] if hue else [])], 
                     hue=hue, height=figsize[0]/len(numeric_cols))
        plt.show()
    
    @staticmethod
    def plot_time_series(df, time_col, value_col, figsize=(12, 6)):
        """Create time series plot.
        
        Args:
            df (pd.DataFrame): Input dataframe
            time_col (str): Name of time column
            value_col (str): Name of value column
            figsize (tuple): Figure size
        """
        plt.figure(figsize=figsize)
        sns.lineplot(data=df, x=time_col, y=value_col)
        plt.title(f'Time Series of {value_col}', fontsize=14)
        plt.xticks(rotation=45)
        plt.show()
    
    @staticmethod
    def test_normality(df, numeric_cols, alpha=0.05):
        """Perform normality tests on numeric columns.
        
        Args:
            df (pd.DataFrame): Input dataframe
            numeric_cols (list): List of numeric column names
            alpha (float): Significance level
            
        Returns:
            pd.DataFrame: Results of normality tests
        """
        results = []
        for col in numeric_cols:
            data = df[col].dropna()
            stat, p_shapiro = stats.shapiro(data)
            is_normal_shapiro = p_shapiro > alpha
            
            stat, p_ks = stats.kstest(data)
"""
    @staticmethod
    def plot(df, method='scatter', x=None, y=None, hue=None):
        plt.figure(figsize=(8, 6))
        if method == 'scatter':
            sns.scatterplot(data=df, x=x, y=y, hue=hue)
        elif method == 'box':
            sns.boxplot(data=df, x=x, y=y, hue=hue)
        elif method == 'line':
            sns.lineplot(data=df, x=x, y=y, hue=hue)
        elif method == 'reg':
            sns.regplot(data=df, x=x, y=y)
        else:
            raise ValueError("Method must be one of 'scatter', 'box', 'line', 'reg'")
        plt.tight_layout()
        plt.show()
    @staticmethod
    def plot_categorical_count(df, categorical_cols):
        n_cols = 2
        n_rows = (len(categorical_cols) + 1) // n_cols
        plt.figure(figsize=(15, 5 * n_rows))
        for i, col in enumerate(categorical_cols, 1):
            plt.subplot(n_rows, n_cols, i)
            sns.countplot(data=df, x=col, palette='Set2')
            plt.title(f"Count Plot of {col}")
            plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
    @staticmethod
    def plot_numeric_distribution(df, numeric_cols):
        n_cols = 2
        n_rows = (len(numeric_cols) + 1) // n_cols
        plt.figure(figsize=(15, 5 * n_rows))
        for i, col in enumerate(numeric_cols, 1):
            plt.subplot(n_rows, n_cols, i)
            sns.histplot(df[col], kde=True, bins=30)
            plt.title(f"Distribution of {col}")
        plt.tight_layout()
        plt.show()
    @staticmethod
    def plot_correlation_matrix(df, method='spearman'):
        corr = df.select_dtypes(include=np.number).corr(method=method)
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, cmap='coolwarm', fmt='.2f', linewidths=.5)
        plt.title(f"{method.capitalize()} Correlation Matrix")
        plt.show()
"""

class Polo:
    @staticmethod
    def split_data(df, target, test_size=0.1, val_size=0.1, random_state=42):
        """
        Splits the data into 80% train, 10% validation, and 10% test sets.

        Args:
            df (pd.DataFrame): Input dataframe.
            target (str): Target column name.
            test_size (float): Proportion of the data to allocate to the test set.
            val_size (float): Proportion of the data to allocate to the validation set.
            random_state (int): Random seed for reproducibility.

        Returns:
            Tuple of: X_train, X_val, X_test, y_train, y_val, y_test
        """
        X = df.drop(columns=[target])
        y = df[target]

        # First split: 80% train, 20% temp (val + test)
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=(val_size + test_size), random_state=random_state,
            stratify=y
        )

        # Second split: 50/50 of remaining 20% → 10% val, 10% test
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=random_state,
            stratify=y_temp
        )

        return X_train, X_val, X_test, y_train, y_val, y_test

    @staticmethod
    def create_preprocessor(X):
        numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

        numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
        categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore'))])

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ])
        return preprocessor
    @staticmethod
    def evaluate_regression(y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        print(f"MAE: {mae:.4f}\nMSE: {mse:.4f}\nRMSE: {rmse:.4f}\nR2: {r2:.4f}")
    @staticmethod
    def evaluate_classification(y_true, y_pred, y_prob=None):
        print(confusion_matrix(y_true, y_pred))
        print(classification_report(y_true, y_pred))

        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1] if y_prob.ndim > 1 else y_prob)
            plt.plot(fpr, tpr, label=f'ROC AUC = {roc_auc_score(y_true, y_prob[:,1] if y_prob.ndim > 1 else y_prob):.2f}')
            plt.plot([0, 1], [0, 1], linestyle='--')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curve')
            plt.legend()
            plt.show()

            precision, recall, _ = precision_recall_curve(y_true, y_prob[:, 1] if y_prob.ndim > 1 else y_prob)
            plt.plot(recall, precision)
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title('Precision-Recall Curve')
            plt.show()
