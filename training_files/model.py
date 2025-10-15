import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support
from sklearn.impute import SimpleImputer
import joblib
import warnings
warnings.filterwarnings("ignore")


class ExoplanetXGBoostGPU:
    """
    GPU-accelerated XGBoost pipeline for NASA Kepler Exoplanet Classification.
    """

    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.X_train, self.X_test = None, None
        self.y_train, self.y_test = None, None
        self.y_train_encoded, self.y_test_encoded = None, None
        self.imputer, self.scaler, self.label_encoder = None, None, None
        self.model = None
        self.feature_names = None

    def load_data(self):
        """Load dataset."""
        print("Loading data...")
        self.df = pd.read_csv(self.data_path, comment="#")
        print(f"Dataset shape: {self.df.shape}")
        print(f"Columns: {self.df.columns.tolist()}")
        return self.df

    def preprocess_data(self):
        """Full preprocessing pipeline for XGBoost."""
        print("\n" + "="*50)
        print("PREPROCESSING DATA")
        print("="*50)

        if 'koi_pdisposition' not in self.df.columns:
            raise ValueError("Target column 'koi_pdisposition' not found in dataset!")

        y = self.df['koi_pdisposition'].copy()
        feature_cols = [
            'koi_period', 'koi_impact', 'koi_duration', 'koi_depth',
            'koi_prad', 'koi_teq', 'koi_insol', 'koi_model_snr',
            'koi_steff', 'koi_slogg', 'koi_srad', 'koi_kepmag',
            'koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec'
        ]
        available_features = [col for col in feature_cols if col in self.df.columns]
        X = self.df[available_features].copy()

        print(f"Using {len(available_features)} features.")

        # Remove missing targets
        mask = y.notna()
        X = X[mask]
        y = y[mask]

        # Impute missing values
        self.imputer = SimpleImputer(strategy='median')
        X_imputed = self.imputer.fit_transform(X)
        X = pd.DataFrame(X_imputed, columns=available_features)

        # Feature engineering
        print("Adding engineered features...")
        if 'koi_prad' in X.columns and 'koi_period' in X.columns:
            X['density_proxy'] = X['koi_prad'] / (X['koi_period'] ** (1/3))
        if 'koi_depth' in X.columns and 'koi_prad' in X.columns:
            X['depth_radius_ratio'] = X['koi_depth'] / (X['koi_prad'] ** 2 + 1e-10)
        if 'koi_teq' in X.columns and 'koi_steff' in X.columns:
            X['temp_ratio'] = X['koi_teq'] / (X['koi_steff'] + 1e-10)
        if all(col in X.columns for col in ['koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec']):
            X['total_fp_flags'] = X[['koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec']].sum(axis=1)
        if 'koi_model_snr' in X.columns and 'koi_depth' in X.columns:
            X['snr_depth_product'] = X['koi_model_snr'] * X['koi_depth']
        if 'koi_prad' in X.columns and 'koi_insol' in X.columns:
            X['habitability_index'] = X['koi_prad'] * np.sqrt(X['koi_insol'])

        self.feature_names = X.columns.tolist()

        # Encode labels
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)

        # Split data
        self.X_train, self.X_test, self.y_train_encoded, self.y_test_encoded = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )

        # Scale features (XGBoost doesn’t need it strictly, but improves numeric stability)
        self.scaler = RobustScaler()
        self.X_train = pd.DataFrame(
            self.scaler.fit_transform(self.X_train),
            columns=self.X_train.columns
        )
        self.X_test = pd.DataFrame(
            self.scaler.transform(self.X_test),
            columns=self.X_test.columns
        )

        print("Preprocessing complete!")
        print(f"Train shape: {self.X_train.shape}, Test shape: {self.X_test.shape}")

    def train_xgboost_gpu(self):
        """Train XGBoost with GPU acceleration."""
        print("\n" + "="*50)
        print("TRAINING XGBOOST (GPU)")
        print("="*50)

        params = {
            'objective': 'multi:softprob',
            'num_class': len(np.unique(self.y_train_encoded)),
            'tree_method': 'gpu_hist',
            'gpu_id': 0,
            'max_depth': 8,
            'learning_rate': 0.1,
            'n_estimators': 500,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'gamma': 0.1,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': 42
        }

        dtrain = xgb.DMatrix(self.X_train.values, label=self.y_train_encoded)
        dtest = xgb.DMatrix(self.X_test.values, label=self.y_test_encoded)

        evals = [(dtrain, 'train'), (dtest, 'eval')]
        self.model = xgb.train(
            params,
            dtrain,
            num_boost_round=500,
            evals=evals,
            early_stopping_rounds=20,
            verbose_eval=50
        )

        # Evaluate
        preds = self.model.predict(dtest)
        y_pred = np.argmax(preds, axis=1)
        accuracy = accuracy_score(self.y_test_encoded, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            self.y_test_encoded, y_pred, average='weighted'
        )

        print("\nXGBoost GPU Results:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(self.y_test_encoded, y_pred, target_names=self.label_encoder.classes_))

        # Feature importance
        importance = self.model.get_score(importance_type='gain')
        sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        print("\nTop 10 Important Features:")
        for i, (feat, score) in enumerate(sorted_importance[:10]):
            print(f"{i+1}. {feat}: {score:.4f}")

    def save_model(self, prefix='exoplanet_xgb_gpu'):
        """Save XGBoost model and preprocessors."""
        print("\n" + "="*50)
        print("SAVING MODEL AND PREPROCESSING OBJECTS")
        print("="*50)

        self.model.save_model(f"{prefix}.json")
        joblib.dump(self.scaler, f"{prefix}_scaler.pkl")
        joblib.dump(self.imputer, f"{prefix}_imputer.pkl")
        joblib.dump(self.label_encoder, f"{prefix}_label_encoder.pkl")
        joblib.dump(self.feature_names, f"{prefix}_features.pkl")

        print("✅ Model and preprocessing artifacts saved successfully.")


# ------------------- Main Execution ------------------- #
if __name__ == "__main__":
    data_path = "/content/kepler_data.csv"

    clf = ExoplanetXGBoostGPU(data_path)
    clf.load_data()
    clf.preprocess_data()
    clf.train_xgboost_gpu()
    clf.save_model()
