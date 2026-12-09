import ssl
from time import perf_counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import shap
import streamlit as st
import plotly.express as px
import networkx as nx
import plotly.graph_objects as go

from plotly.colors import sample_colorscale
from scipy.sparse import issparse
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.neighbors import NearestNeighbors
from scipy.stats import median_abs_deviation
from sklearn import svm
from matplotlib.colors import ListedColormap
from sklearn.decomposition import PCA
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize
from pymoo.indicators.hv import HV
from pymoo.core.mutation import Mutation
from pymoo.core.sampling import Sampling
from pymoo.core.repair import Repair
from pymoo.core.crossover import Crossover
from pymoo.core.problem import Problem
from pymoo.core.callback import Callback
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting



ssl._create_default_https_context = ssl._create_unverified_context
from ucimlrepo import fetch_ucirepo 

encoder = LabelEncoder()
# fetch dataset 
predict_students_dropout_and_academic_success = fetch_ucirepo(id=697) 
  
# data (as pandas dataframes) 
X = predict_students_dropout_and_academic_success.data.features 
y = predict_students_dropout_and_academic_success.data.targets 

y['Target'] = encoder.fit_transform(y['Target'])
immutable_features = [
    "Marital Status",
    "Gender",
    "Age at enrollment",
    "Application mode",
    "Course",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation"
]
increase_Feature = [
    "Curricular units 1st sem (approved)",
    "Curricular units 2nd sem (approved)"
]
decrease_Feature = [
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (without evaluations)"
]

continuous_feature = [
    "Previous qualification (grade)",
    "Admission grade",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (grade)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]
grade_cols = [
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (grade)",
]
categorical_features = [
    "Marital Status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation"
]
binary_features= [
        "Displaced",
        "Educational special needs",
        "Debtor",
        "Tuition fees up to date",
        "Gender",
        "Scholarship holder",
        "International",
        "Daytime/evening attendance"
    ]

for index,label in enumerate(encoder.classes_):
    print(f"{label} = {index}")

st.set_page_config(
    page_title="counterfactual explanation",
    layout="wide",
)
st.title("Counterfactual explanation for student dropout prediction")
tab1,tab2,tab3,tab4,tab5, tab6, tab7, tab8 = st.tabs([
    "Data",
    "Model",
    "SHAP Values",
    "Counterfactuals",
    "Multi-objective evaluation",
    "Feasible Path Evaluation",
    "Performance",
    "Pareto Front Graphs"
    ])
with tab1:
    st.subheader("Dataset")
    st.dataframe(X.join(y), use_container_width=True)
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.3, stratify=y, random_state=32)

model = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_train,y_train)
predict = model.predict(X_test)
colors = ['blue', 'orange', 'green']
CLS = list(encoder.classes_)

# modelFeatureImportance = model.fit(X_train,y_train)
# featureImportance = modelFeatureImportance.feature_importances_
# indicesFeature = np.argsort(featureImportance)[::-1]
# thresholdFeature = 0.05
# importantFeatureIndices = [i for i in range(len(featureImportance)) if featureImportance[i]>=thresholdFeature]
# X_important = X_train[:,importantFeatureIndices]
# X_test_important = X_test[:,importantFeatureIndices]


with tab2:
    st.subheader("Model performance")
    st.write(f"accuracy: {accuracy_score(y_test,predict):.3f}\n")
    st.subheader("Confusion Matrix")
    disp = ConfusionMatrixDisplay.from_predictions(y_test, predict, display_labels=CLS, cmap="Blues", colorbar=False)
    st.pyplot(disp.figure_, use_container_width=False) 
    plt.close(disp.figure_)  
        
# modelSVM = svm.SVC(decision_function_shape='ovo', probability=True).fit(X_train,y_train)
# print(f"accuracy score{accuracy_score(y_test,predict)}")



with tab3:
    class_ids = model.classes_
    class_names = encoder.inverse_transform(class_ids).tolist()

    selected_class_name = st.selectbox(
        "select target class",
        options=class_names,
        index=class_names.index("Enrolled")
    )
    class_col = class_names.index(selected_class_name)
    selected_class = class_ids[class_col]
    proba_test = model.predict_proba(X_test)
    predictedLabes = class_ids[proba_test.argmax(axis=1)]
    true_labels = y_test.to_numpy().ravel()
    ok = np.flatnonzero(
        (true_labels==selected_class)&(predictedLabes==selected_class)
    )
    
    ##count probability for class enrolled
    # # ok = np.where((y_test.values==1)&(proba_test.argmax(1)==1))[0]
    # ok = np.flatnonzero(
    #     (true_labels == 1) &
    #     (proba_test.argmax(axis=1) == 1)
    # )

    if len(ok) == 0:
        st.warning("Tidak ada instance kelas 1 yang diprediksi dengan benar.")
        st.stop()

    default_index = int(np.abs(proba_test[ok, 1] - 0.88).argmin())
    i = st.selectbox(
        "Select x0 (correctly predicted Enrolled student)",
        options=ok.tolist(),
        index=default_index,
        format_func=lambda pos: (
            f"Dataset row {X_test.index[pos]} | "
            f"P({selected_class}) = {proba_test[pos, class_col]:.3f}"
        ),
        key="selected_x0_position"
    )

x0_id = int(X_test.index[i])
if "results_by_x0" not in st.session_state:
    st.session_state["results_by_x0"] = {}
instance_results = st.session_state["results_by_x0"].setdefault(x0_id, {})

x0 = X_test.iloc[i]
i_lama = int(ok[np.abs(proba_test[ok, 1] - 0.88).argmin()])

pred_c = int(model.classes_[proba_test[i].argmax()])
print("student feature:\n",x0.to_string())
print("\n real label:", encoder.inverse_transform([y_test.iloc[i]])[0])
print("probability: ", dict(zip(encoder.classes_,proba_test[i].round(3))))
print("model predict: ", encoder.inverse_transform([pred_c])[0])

with tab3:
    st.subheader("SHAP waterfall plot")
    explainer = shap.TreeExplainer(model)
    shapValues = explainer(X_test)
    bestFeatures = np.argsort(np.abs(shapValues.values[i, :, pred_c]))[::-1][:5]
    selected_features = X_test.columns[bestFeatures].tolist()
    shap.plots.waterfall(
    shapValues[i, :, pred_c],
    max_display=X_test.shape[1],
    show=True
    )

    fig = plt.gcf()
    fig.set_size_inches(12, 20)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    

    # axes.set_title(f"Scatter plot based on SHAP Values {X.columns[bestFeatureX]} vs {X.columns[bestFeatureY]}")
    # axes.set_xlabel(f"SHAP Value {X.columns[bestFeatureX]}")
    # axes.set_ylabel(f"SHAP Value {X.columns[bestFeatureY]}")
    # axes.legend()
    # st.pyplot(fig2)
    st.subheader("Selected instance(x0)")
    df_x0 = x0.to_frame().T.assign(target=encoder.inverse_transform([pred_c])[0])

    st.dataframe(df_x0, use_container_width=True)  
   
    st.subheader("Top 5 SHAP Features")

    st.dataframe(
    pd.DataFrame({
        "Feature": selected_features,
        "SHAP Value": shapValues.values[i, bestFeatures, pred_c]
    }),use_container_width=True)

    # X_test_scaled = X_test.copy()
 

    ec_features = X.columns.tolist()


    graph_features = X_train.columns.tolist()

    X_train_graph = X_train[graph_features].copy()
    X_test_graph = X_test[graph_features].copy()
    x0_graph = x0[graph_features].to_frame().T

    graph_categorical = [col for col in graph_features if col in categorical_features]
    graph_binary = [col for col in graph_features if col in binary_features]
    graph_numerical = [col for col in graph_features if col not in categorical_features + binary_features]

    transformers = []

    if graph_numerical:
        transformers.append(
            ("num", StandardScaler(), 
             graph_numerical))

    if graph_categorical:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore"),
             graph_categorical))

    if graph_binary:
        transformers.append(
        ("bin", "passthrough", graph_binary)
    )

    preprocessing = ColumnTransformer(
        transformers=transformers
    )
    
    X_train_scaled = preprocessing.fit_transform(X_train_graph)
    X_test_scaled = preprocessing.transform(X_test_graph)
    X0_scaled = preprocessing.transform(x0_graph)

    if hasattr(X_train_scaled, "toarray"):
        X_train_scaled = X_train_scaled.toarray()

    if hasattr(X_test_scaled, "toarray"):
        X_test_scaled = X_test_scaled.toarray()

    if hasattr(X0_scaled, "toarray"):
        X0_scaled = X0_scaled.toarray()

    k = 5
    knn = NearestNeighbors(
        n_neighbors=k+1,
        metric='euclidean',
        algorithm='auto'
        )
    knn.fit(X_train_scaled)
    distances, indices = knn.kneighbors(X_train_scaled)

# Calculate average KNN distances for training instances


    distances_train = distances[:, 1:]

    mean_knn_distances = distances_train.mean(axis=1)


    percentile = 90
    tau = np.percentile(mean_knn_distances, percentile)

    st.subheader("KNN Distance Distribution")

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.hist(
        mean_knn_distances,
        bins=20,
        color="cornflowerblue",
        edgecolor="white",
        alpha=0.85
    )


    ax.axvline(
        tau,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Threshold (P{percentile}) = {tau:.3f}"
    )

    ax.set_title("Distribution of Average KNN Distances")
    ax.set_xlabel("Average KNN Distance")
    ax.set_ylabel("Number of Training Instances")

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)

    st.write(f"Plausibility threshold (τ): {tau:.4f}")

    G = nx.Graph()
    G.add_nodes_from(range(len(X_train_scaled)))
    for node_idx in range(len(X_train_scaled)):
        neighbors_added = 0
        for j, dist in zip(indices[node_idx], distances[node_idx]):
            if node_idx==j:
                continue
            G.add_edge(node_idx, int(j), weight=float(dist))
            neighbors_added += 1
            if neighbors_added == k:
               break
    distances_x0, indices_x0 = knn.kneighbors(X0_scaled, n_neighbors=k)
    G.add_node("x0")
    for j, dist in zip(indices_x0[0], distances_x0[0]):
        G.add_edge("x0", int(j), weight=float(dist))

    st.write("connected components:", nx.number_connected_components(G))

    st.subheader("KNN Graph Visualization")

    pca = PCA(n_components=2, svd_solver="full")

    train_pca = pca.fit_transform(X_train_scaled)
    x0_pca = pca.transform(X0_scaled)

    st.write(
    "Total explained variance:",
    pca.explained_variance_ratio_.sum()
    )
    
    pos = {
        node_idx: train_pca[node_idx]
        for node_idx in range(len(X_train_scaled))
    }
    pos["x0"] = x0_pca[0]

    train_labels = np.asarray(y_train).ravel()

    class_colors = {
        "Dropout": "#2556ce",
        "Enrolled": "#e53e3e",
        "Graduate": "#28a16a",
    }

    fig, ax = plt.subplots(figsize=(14, 8))

   
    normal_edges = [
        (u, v)
        for u, v in G.edges()
        if u != "x0" and v != "x0"
    ]

    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=normal_edges,
        edge_color="gray",
        width=0.6,
        alpha=0.18,
        ax=ax,
    )

    x0_edges = list(G.edges("x0"))

    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=x0_edges,
        edge_color="gold",
        width=2.5,
        alpha=1.0,
        ax=ax,
    )

    for class_id, class_name in enumerate(encoder.classes_):
        mask = train_labels == class_id

        ax.scatter(
            train_pca[mask, 0],
            train_pca[mask, 1],
            color=class_colors.get(class_name, "gray"),
            s=22,
            edgecolors="white",
            linewidths=0.25,
            alpha=0.85,
            label=class_name,
            zorder=3,
        )

    ax.scatter(
        x0_pca[0, 0],
        x0_pca[0, 1],
        marker="*",
        s=300,
        color="#ffd23f",
        edgecolors="black",
        linewidths=1.3,
        label=r"$x_0$",
        zorder=5,
    )

    ax.annotate(
        r"$x_0$",
        xy=x0_pca[0],
        xytext=(8, 8),
        textcoords="offset points",
        fontsize=12,
        fontweight="bold",
        zorder=6,
    )

    variance = pca.explained_variance_ratio_

    ax.set_xlabel(
        f"PC1 ({variance[0]:.1%} explained variance)"
    )
    ax.set_ylabel(
        f"PC2 ({variance[1]:.1%} explained variance)"
    )

    ax.set_title(
        f"Full-feature KNN Graph | "
        f"{len(graph_features)} original features | k={k}"
    )

    ax.grid(alpha=0.15)
    ax.legend(loc="upper right")

    # NetworkX dapat menyembunyikan tick sumbu.
    ax.set_axis_on()
    ax.tick_params(
        axis="both",
        which="both",
        bottom=True,
        left=True,
        labelbottom=True,
        labelleft=True,
    )

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    df_x0_edges = pd.DataFrame({
        "Source": ["x0"] * len(indices_x0[0]),
        "Neighbor": indices_x0[0],
        "Weight": distances_x0[0],
    })

    st.subheader(f"Weight x₀ to {len(df_x0_edges)} closest neighbors")

    st.dataframe(
        df_x0_edges.style.format({"Weight": "{:.6f}"}),
        use_container_width=True,
        hide_index=True,
    )

    shap_x0 = shapValues.values[i, :, pred_c]
    abs_shap = np.abs(shap_x0)
    actionable_mask = np.ones(len(ec_features), dtype=bool)
    eplsilon = 1e-6
    weights = actionable_mask * (abs_shap + eplsilon)
    mutation_probabilities = weights / weights.sum()

    st.dataframe(
        pd.DataFrame({
            "Feature": ec_features,
            "SHAP Value": shap_x0,
            "Absolute SHAP Value": abs_shap,
            "Mutation Probability": mutation_probabilities,
        }),
        use_container_width=True,
    )


with tab3:
    with st.expander("Immutable feature matches for all x0 candidates"):
        train_counts = X_train.groupby(immutable_features, dropna=False).size()
        x0_check = X_test.iloc[ok][immutable_features].join(
            train_counts.rename("immutable_matches"), on=immutable_features
        )
        x0_check["immutable_matches"] = x0_check["immutable_matches"].fillna(0).astype(int)
        x0_check["dataset_row"] = x0_check.index
        x0_check["selected_x0"] = x0_check.index == x0_id
        n_matched = int((x0_check["immutable_matches"] > 0).sum())
        st.write(f"x0 candidates with at least one immutable match: {n_matched}/{len(x0_check)}")
        st.dataframe(x0_check[["dataset_row", "selected_x0", "immutable_matches"]]
                     .sort_values("immutable_matches", ascending=False), hide_index=True)


grades = X_train[grade_cols].to_numpy(dtype=float)
fractional = ~np.isclose(grades, np.rint(grades), atol=1e-8, rtol=0)

actionable_features = np.array([feature not in immutable_features for feature in ec_features], dtype=bool)
increaseFeature = np.array([feature in increase_Feature for feature in ec_features], dtype=bool)
decreaseFeature = np.array([feature in decrease_Feature for feature in ec_features], dtype=bool)
shap_x0 = shapValues.values[i, :, pred_c]
abs_shap = np.abs(shap_x0)
actionable_mask = np.ones(len(ec_features), dtype=bool)
eplsilon = 1e-6
weights = actionable_features * (abs_shap + eplsilon)
mutation_probabilities = weights / weights.sum()
def generate_population(pop_size):
    population = []
    perturbation_scale = 0.1
    for _ in range(pop_size):
        chromosome = x0.copy()
        for j in range(len(chromosome)):
            if chromosome.index[j] not in immutable_features:
                std = X_train.iloc[:,j].std()
                chromosome.iloc[j] += np.random.normal(
                loc=0,
                scale=perturbation_scale*std
            )
        population.append(chromosome.values)
    return population

#NSGA2
class FeatureDomain:
    def __init__(self, X_train,x0,immutable,increase, decrease,categorical_features, binary_features,continuous_features):
        self.names = X_train.columns.tolist()
        self.x0 = np.asarray(x0, dtype=float).reshape(-1)
        self.n = len(self.names)
        feature_groups = {
            "immutable": immutable,
            "increase": increase,
            "decrease": decrease,
            "categorical": categorical_features,
            "binary": binary_features,
            "continuous": continuous_features
        }

        for label, group in feature_groups.items():
            unknown = set(group) - set(self.names)
            if unknown:
                raise ValueError(
                    f"Unknown features in {label}: {unknown}"
                )
        self.mutable = np.array([f not in immutable for f in self.names],dtype=bool)
        self.increase = np.array([f in increase for f in self.names],dtype=bool)
        self.decrease = np.array([f in decrease for f in self.names],dtype=bool)
        if np.any(self.increase & self.decrease):
            raise ValueError("Features cannot be both in increase and decrease sets.")
        if np.any((self.increase|self.decrease)&~self.mutable):
            raise ValueError("Features in increase or decrease sets must be mutable.")
        self.cat_names = set(categorical_features) & set(self.names)
        self.binary_names = set(binary_features) & set(self.names)
        self.discrete_names = self.cat_names | self.binary_names
        self.continuous_names =(set(continuous_features) & set(self.names))
        self.integer_names = (set(self.names) - self.discrete_names - self.continuous_names)
        groups = [
            self.cat_names,
            self.binary_names,
            self.continuous_names
        ]
        if any(groups[i] & groups[j]
            for i in range(len(groups))
                for j in range(i+1,len(groups))):
            raise ValueError("Feature type must not overlap")

        self.allowed = {
            f:np.sort(X_train[f].dropna().to_numpy(dtype=float))
            for f in self.discrete_names
        }

        self.allowed = {f:np.unique(v) for f, v in self.allowed.items()}
        self.lower= X_train.min().to_numpy(dtype=float)
        self.upper= X_train.max().to_numpy(dtype=float)
        self.std = X_train.std().to_numpy(dtype=float)

        self.lower = np.minimum(self.lower,self.x0)
        self.upper = np.maximum(self.upper,self.x0)
        for j,f in enumerate(self.names):
            if f in self.discrete_names:
               self.allowed[f] = np.unique(np.append(self.allowed[f],self.x0[j]))
        
        self.allowed_by_index = {}
        for j,f in enumerate(self.names):
            if f in self.discrete_names:
                vals = self.allowed[f]
                if self.increase[j]:
                    vals = vals[vals>=self.x0[j]]
                if self.decrease[j]:
                    vals = vals[vals<=self.x0[j]]
                if not len(vals):
                    raise ValueError(f"No allowed values for feature {f} after applying increase/decrease constraints.")
                self.allowed_by_index[j] = vals

    def repair(self, X):
        Y = np.asarray(X, dtype=float).copy()
        if Y.ndim == 1:
            Y = Y[None, :]
        if Y.shape[1] != self.n:
            raise ValueError(f"Input array must have {self.n} features, got {Y.shape[1]}.")
        if not np.all(np.isfinite(Y)):
            raise ValueError("Input array contains non-finite values.")
        Y=np.clip(Y, self.lower, self.upper)
        Y[:,~self.mutable]= self.x0[~self.mutable]
        for j, name in enumerate(self.names):
            if not self.mutable[j]:
                continue
            if self.increase[j]:
                Y[:,j] = np.maximum(Y[:,j], self.x0[j])
            if self.decrease[j]:
                Y[:,j] = np.minimum(Y[:,j], self.x0[j])
            if j in self.allowed_by_index:
                choices = self.allowed_by_index[j]
                Y[:,j] = choices[np.abs(Y[:,j,None]-choices[None,:]).argmin(axis=1)]
            elif name in self.integer_names:
                Y[:,j] = np.rint(Y[:,j])
        return Y

    def is_valid(self, X, atol=1e-8):
        Y = np.atleast_2d(np.asarray(X, dtype=float))
        valid = np.all(np.isfinite(Y),axis=1)
        valid &= np.all(
            np.isclose(
                Y[:,~self.mutable],
                self.x0[~self.mutable],
                atol=atol,
                rtol=0
            ),axis=1
        )
        valid &=np.all(
            Y>=self.lower-atol,
            axis=1
        )
        valid &=np.all(
            Y<=self.upper+atol,
            axis=1
        )
        #directional
        valid &=np.all(
            Y[:,self.increase]>=self.x0[self.increase]-atol,
            axis=1
        )
        valid &=np.all(
             Y[:,self.decrease]<=self.x0[self.decrease]+atol,
             axis=1
        )

        for j,name in enumerate(self.names):
            if j in self.allowed_by_index:
                valid &= np.isin(
                    Y[:,j],
                    self.allowed_by_index[j]
                )
            elif name in self.integer_names:
                valid &= np.isclose(
                    Y[:,j],
                    np.rint(Y[:,j]),
                    atol=atol,
                    rtol=0
                )
        return valid

domain = FeatureDomain(
    X_train=X_train,
    x0=x0,
    immutable=immutable_features,
    increase=increase_Feature,
    decrease=decrease_Feature,
    categorical_features=categorical_features,
    binary_features=binary_features,
    continuous_features=continuous_feature
)


class CostumSampling(Sampling):
    def __init__(self, domain, perturbation_scale=0.1):
        super().__init__()
        self.domain = domain
        self.perturbation_scale = perturbation_scale

    def _do(self,problem,n_samples, **kwargs):
        rng = kwargs.get("random_state")
        if rng is None:
            rng = np.random.default_rng()
        samples = np.tile(self.domain.x0,(n_samples,1))
        for i in range(n_samples):
            for j,name in enumerate(self.domain.names):
                if not self.domain.mutable[j]:
                    continue
                if j in self.domain.allowed_by_index:
                    # Categorical codes are labels: sample choices, not numeric distances.
                    if rng.random() < 0.2:
                        samples[i,j] = rng.choice(self.domain.allowed_by_index[j])
                    continue
                std = self.domain.std[j]
                if not np.isfinite(std) or std <= 0:
                    continue
                delta = rng.normal(0,self.perturbation_scale*std)
                if self.domain.increase[j]:
                    delta = abs(delta)
                elif self.domain.decrease[j]:
                    delta = -abs(delta)
                samples[i,j] += delta
        samples[0] = self.domain.x0
        return self.domain.repair(samples)

class ShapMutation(Mutation):
    def __init__(self,domain,mutation_probabilities,perturbation_scale=0.1):
        super().__init__(prob=1.0)
        self.domain = domain
        self.perturbation_scale = perturbation_scale
        probabilities = np.asarray(mutation_probabilities,dtype=float).copy()
        probabilities[~domain.mutable] = 0
        if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
            raise ValueError("Mutation probabilities must be finite and non-negative.")
        if probabilities.sum() == 0 and np.any(domain.mutable):
            probabilities = domain.mutable.astype(float)
        self.mutation_probabilities = probabilities / probabilities.sum() if probabilities.sum() else probabilities

    def _do(self,problem,X, **kwargs):
        rng = kwargs.get("random_state")
        if rng is None:
            rng = np.random.default_rng()
        Y = X.copy()
        if not np.any(self.domain.mutable):
            return Y
        for i in range(len(Y)):
            j = rng.choice(X.shape[1],p=self.mutation_probabilities)
            # Reversion encourages fewer changed features without a third objective.
            if rng.random() < 0.1:
                Y[i,j] = self.domain.x0[j]
            elif j in self.domain.allowed_by_index:
                choices = self.domain.allowed_by_index[j]
                choices = choices[choices != Y[i,j]]
                if len(choices):
                    Y[i,j] = rng.choice(choices)
            else:
                scale = self.perturbation_scale*self.domain.std[j]
                if np.isfinite(scale) and scale > 0:
                    delta = rng.normal(0,scale)
                    if self.domain.names[j] in self.domain.integer_names:
                        delta = np.rint(delta)
                        if delta == 0:
                            delta = rng.choice([-1,1])
                    Y[i,j] += delta
        return self.domain.repair(Y)

class DomainRepair(Repair):
    def __init__(self,domain):
        super().__init__()
        self.domain = domain

    def _do(self,problem,X,**kwargs):
        return self.domain.repair(X)

class MixedCrossover(Crossover):
    def __init__(self,domain,crossover_probabilities=0.9):
        super().__init__(2,2,prob=crossover_probabilities)
        self.domain = domain

    def _do(self,problem,X,**kwargs):
        # X shape: (2 parents, number of matings, number of features).
        n_matings = X.shape[1]
        rng = kwargs.get("random_state")
        if rng is None:
            rng = np.random.default_rng()
        Y = X.copy()
        for j,name in enumerate(self.domain.names):
            if name in self.domain.discrete_names:
                swap = rng.random(n_matings) < 0.5
                Y[0,swap,j] = X[1,swap,j]
                Y[1,swap,j] = X[0,swap,j]
            else:
                # Arithmetic crossover for numerical features; repair rounds integers.
                alpha = rng.random(n_matings)
                Y[0,:,j] = alpha*X[0,:,j] + (1-alpha)*X[1,:,j]
                Y[1,:,j] = (1-alpha)*X[0,:,j] + alpha*X[1,:,j]
        return self.domain.repair(Y.reshape(-1,self.domain.n)).reshape(Y.shape)

class CounterfactualProblem(Problem):
    def __init__(self,model,x0,target_class,domain,preprocessing,knn,k,tau,X_train):
        super().__init__(
            n_var=domain.n,
            n_obj=3,
            n_ieq_constr=2,
            xl=domain.lower,
            xu=domain.upper
        )
        self.model = model
        self.x0 = np.asarray(x0,dtype=float)
        self.target_class = target_class
        self.target = list(model.classes_).index(target_class)
        self.domain = domain
        self.preprocessing = preprocessing
        self.knn = knn
        self.k = k
        self.tau = tau
        mad = median_abs_deviation(X_train,axis=0,scale=1.0)
        ##Hybrid Gower-MAD: Gower aggregation/mismatch + Wachter numeric scaling.
        ##epsilon is a numerical safeguard, not a formula attributed to either paper.
        # self.mad_epsilon = 1e-8
        # self.distance_scale = np.maximum(mad,self.mad_epsilon)
        ## using std instead of epsilon to avoid high number
        std = np.std(X, axis=0, ddof=0)
        self.distance_scale = np.where(mad == 0, std, mad)
        # Fitur konstan memiliki MAD dan STD nol. Hindari pembagian 0/0.
        self.distance_scale[np.ptp(X, axis=0) == 0] = 1.0
        self.numeric_indices = [j for j,f in enumerate(domain.names) if f not in domain.discrete_names]
        self.discrete_indices = list(domain.allowed_by_index)

    def get_metrics(self,X):
        Y = np.atleast_2d(np.asarray(X,dtype=float))
        df = pd.DataFrame(Y,columns=self.domain.names)
        proba_population = self.model.predict_proba(df)
        predict_population = self.model.classes_[proba_population.argmax(axis=1)]
        targetLoss = 1-proba_population[:,self.target]
        # Modified Gower: average per-feature distance; numeric denominator is MAD, not range.
        proximity = np.sum(
            np.abs(Y[:,self.numeric_indices]-self.x0[self.numeric_indices]) /
            self.distance_scale[self.numeric_indices],axis=1
        )
        proximity += np.sum(Y[:,self.discrete_indices] != self.x0[self.discrete_indices],axis=1)
        proximity = proximity / self.domain.n
        transformed = self.preprocessing.transform(df)
        if hasattr(transformed,"toarray"):
            transformed = transformed.toarray()
        distances,_ = self.knn.kneighbors(transformed,n_neighbors=self.k)
        mean_knn = distances.mean(axis=1)
        domain_valid = self.domain.is_valid(Y)
        validity = predict_population == self.target_class
        sparsity = np.sum(~np.isclose(Y,self.x0,atol=1e-8,rtol=0),axis=1)
        return pd.DataFrame({
            "target_loss": targetLoss,
            "proximity": proximity,
            "sparsity": sparsity,
            "target_probability": proba_population[:,self.target],
            "prediction": predict_population,
            "validity": validity,
            "mean_knn_distance": mean_knn,
            "plausible": mean_knn <= self.tau,
            "domain_valid": domain_valid
        })

    def _evaluate(self,X,out,*args,**kwargs):
        metrics = self.get_metrics(X)
        out["F"] = metrics[["target_loss","proximity","sparsity"]].to_numpy()
        # pymoo inequality constraints are feasible when G <= 0.
        out["G"] = np.column_stack([
            (metrics["mean_knn_distance"]-self.tau)/max(self.tau,1e-8),
            (~metrics["domain_valid"]).astype(float)
        ])

def feasiblePath(pareto_df, X_train, domain, preprocessing, k,
                 mean_knn_distances, tau, max_edge_distance):
    eligible = pareto_df[["validity", "domain_valid", "plausible"]].all(axis=1)
    columns = ["candidate", "target_probability", "target_loss", "proximity", "sparsity"]
    ranking = pareto_df.loc[eligible, columns].copy()
    ranking["has_feasible_path"] = False
    ranking["feasible_path_cost"] = np.nan
    ranking["n_steps"] = pd.Series(pd.NA, index=ranking.index, dtype="Int64")
    ranking["feasible_path"] = ""

    train = X_train.loc[:, domain.names].to_numpy(dtype=float)
    valid_train = domain.is_valid(train) & (np.asarray(mean_knn_distances) <= tau)
    nodes = np.flatnonzero(valid_train)
    graph = nx.DiGraph()
    graph.add_node("x0")
    graph.add_nodes_from(ranking["candidate"])
    graph.add_nodes_from(nodes)

    def allowed_step(start, end):
        delta = end - start
        return (np.all(delta[domain.increase] >= -1e-8)
                and np.all(delta[domain.decrease] <= 1e-8))

    nearest_distance = None
    if len(nodes):
        profiles = X_train.iloc[nodes].loc[:, domain.names]
        local_knn = NearestNeighbors(metric="euclidean")
        local_knn.fit(preprocessing.transform(profiles))
        n_neighbors = min(k, len(nodes))

        x0_frame = pd.DataFrame([domain.x0], columns=domain.names)
        distances, indices = local_knn.kneighbors(
            preprocessing.transform(x0_frame), n_neighbors=n_neighbors
        )
        nearest_distance = float(distances[0, 0])
        for distance, pos in zip(distances[0], indices[0]):
            node = int(nodes[pos])
            if distance <= max_edge_distance and allowed_step(domain.x0, train[node]):
                graph.add_edge("x0", node, weight=float(distance))

        if len(nodes) > 1:
            # X=None excludes the query row from its own training neighbors.
            distances, indices = local_knn.kneighbors(
                n_neighbors=min(k, len(nodes) - 1)
            )
            for pos, node in enumerate(nodes):
                for distance, other_pos in zip(distances[pos], indices[pos]):
                    other = nodes[other_pos]
                    if distance > max_edge_distance:
                        continue
                    if allowed_step(train[node], train[other]):
                        graph.add_edge(node, other, weight=float(distance))
                    if allowed_step(train[other], train[node]):
                        graph.add_edge(other, node, weight=float(distance))

        # Each candidate only receives incoming edges from training profiles.
        for idx in ranking.index:
            cf_frame = pareto_df.loc[[idx], domain.names]
            cf = cf_frame.to_numpy(dtype=float)[0]
            distances, indices = local_knn.kneighbors(
                preprocessing.transform(cf_frame), n_neighbors=n_neighbors
            )
            for distance, pos in zip(distances[0], indices[0]):
                node = int(nodes[pos])
                if distance <= max_edge_distance and allowed_step(train[node], cf):
                    graph.add_edge(node, ranking.at[idx, "candidate"], weight=float(distance))

    costs, paths = nx.single_source_dijkstra(graph, "x0", weight="weight")
    if len(nodes) == 1 and nodes[0] in costs and not ranking.empty:
        node = int(nodes[0])
        cf_frame = pareto_df.loc[ranking.index, domain.names]

        distances, _ = local_knn.kneighbors(
            preprocessing.transform(cf_frame), n_neighbors=1
        )
        delta = cf_frame.to_numpy(dtype=float) - train[node]
        wrong_direction = (
            (domain.increase & (delta < -1e-8))
            | (domain.decrease & (delta > 1e-8))
        )

        checks = ranking[["candidate"]].copy()
        checks["via node"] = node
        checks["distance node to cf"] = distances[:, 0]
        checks["distance ok"] = distances[:, 0] <= max_edge_distance
        checks["direction ok"] = ~wrong_direction.any(axis=1)

        names = np.asarray(domain.names)
        checks["direction violated"] = [
            ", ".join(names[mask]) for mask in wrong_direction
        ]
        st.dataframe(checks, hide_index=True)
    for idx, candidate in ranking["candidate"].items():
        if candidate in paths:
            path = paths[candidate]
            ranking.at[idx, "has_feasible_path"] = True
            ranking.at[idx, "feasible_path_cost"] = costs[candidate]
            ranking.at[idx, "n_steps"] = len(path) - 1
            ranking.at[idx, "feasible_path"] = " → ".join(map(str, path))

    ranking["rank"] = ranking["feasible_path_cost"].rank(method="min").astype("Int64")
    st.write({
        "Eligible training profiles": len(nodes),
        "Maximum edge distance": float(max_edge_distance),
        "Distance from x0 to nearest eligible profile": nearest_distance,
        "Allowed first steps": graph.out_degree("x0"),
        "Reachable training profiles": sum(node in costs for node in nodes),
    })
    return ranking.sort_values(["rank", "candidate"], na_position="last").reset_index(drop=True)


class EvolutionHistory(Callback):
    def __init__(self):
        super().__init__()
        self.rows = []

    def notify(self,algorithm):
        feasible = np.all(algorithm.pop.get("G") <= 0,axis=1)
        F = algorithm.pop.get("F")
        self.rows.append({
            "generation": algorithm.n_gen,
            "feasible_count": int(feasible.sum()),
            "minimum_constraint_violation": float(algorithm.pop.get("CV").min()),
            "best_feasible_target_loss": float(F[feasible,0].min()) if feasible.any() else np.nan,
            "best_feasible_proximity": float(F[feasible,1].min()) if feasible.any() else np.nan,
            "best_feasible_sparsity": float(F[feasible,2].min()) if feasible.any() else np.nan
        })

with tab4:
    # arr_popSize = []
    # arr_CrossOverProb = []
    # arr_PertubationScale = []
    st.caption(f"Selected x0: dataset row {x0_id}")
    st.subheader("NSGA-II parameters")
    with st.form("nsga2_parameters"):
        target_class = st.selectbox(
            "Target class",[int(c) for c in model.classes_ if c != pred_c],
            format_func=lambda c: encoder.inverse_transform([c])[0],
            index=len(model.classes_)-2
        )
        pop_size = st.selectbox("Population Size",options=[30,60,80,100])
        n_generations = st.number_input("Generations",min_value=1,max_value=1000,value=100,step=10)
        crossover_probabilities = st.selectbox("Crossover probability",options=[0.3,0.5,0.7,0.9])
        perturbation_scale = st.selectbox("Pertubation Scale",options=[0.01,0.05,0.1,0.5])
        seed = st.number_input("Random seed",min_value=0, value=42, step=1)
        # run_seed = int(np.random.default_rng().integers(0, 2**32 - 1))
        col1,col2 = st.columns([1,10])
        run_nsga2 = col1.form_submit_button("Run NSGA-II")
        run_nsga2_30seed = col2.form_submit_button("Run NSGA-II with 30 different seeds")
    st.subheader("selected instance(X0)")
    st.dataframe(df_x0, use_container_width=True)
    st.caption("Immutable features")
    st.dataframe(pd.DataFrame({
        "Feature": ec_features,
        "SHAP Value": shap_x0,
        "Mutable": domain.mutable,
        "Mutation Probability": mutation_probabilities
    }),use_container_width=True)
    objective_names = ["target_loss","proximity","sparsity"]
    if "arr_popSize"not in instance_results:
        instance_results["arr_popSize"] = []
    if "arr_crossoverProb"not in instance_results:
        instance_results["arr_crossoverProb"] = []
    if "arr_pertubationScale"not in instance_results:
        instance_results["arr_pertubationScale"] = []
    if "valid_front"not in instance_results:
        instance_results["valid_front"] = []
    if "arr_hv"not in instance_results:
        instance_results["arr_hv"] = []
    if "time_second"not in instance_results:
        instance_results["time_second"] = []
    if "experiment_runs" not in instance_results:
        instance_results["experiment_runs"] = []

    if run_nsga2:
        
        problem = CounterfactualProblem(
            model=model,x0=x0.values,target_class=target_class,domain=domain,
            preprocessing=preprocessing,knn=knn,k=k,tau=tau,X_train=X_train
        )
        sampling = CostumSampling(domain=domain,perturbation_scale=perturbation_scale)
        population_ = sampling._do(problem,int(pop_size),random_state=np.random.default_rng(int(seed)))
        algorithm = NSGA2(
            pop_size=int(pop_size),
            sampling=population_,
            crossover=MixedCrossover(domain=domain,crossover_probabilities=crossover_probabilities),
            mutation=ShapMutation(domain=domain,mutation_probabilities=mutation_probabilities,
                                  perturbation_scale=perturbation_scale),
            repair=DomainRepair(domain),
            eliminate_duplicates=True
        )
        start = perf_counter()
        with st.spinner("Running NSGA-II..."):
            result = minimize(
                problem,algorithm,termination=("n_gen",int(n_generations)),
                seed=seed, callback= EvolutionHistory(), verbose=False
            )
        time_seconds = perf_counter()-start
        final_population = result.pop.get("X")
        final_metrics = problem.get_metrics(final_population)
        feasible = final_metrics[["plausible","domain_valid"]].all(axis=1).to_numpy()
        feasible_indices = np.flatnonzero(feasible)
        if len(feasible_indices):
            objectives = final_metrics.loc[feasible,["target_loss","proximity","sparsity"]].to_numpy()
            front = NonDominatedSorting().do(objectives,only_non_dominated_front=True)
            pareto_indices = feasible_indices[front]
            pareto_indices = pareto_indices[np.argsort(final_metrics.iloc[pareto_indices]["proximity"])]
        else:
            pareto_indices = np.array([],dtype=int)
        pareto_X = final_population[pareto_indices]
        pareto_metrics = final_metrics.iloc[pareto_indices].reset_index(drop=True)
        pareto_df = pd.concat([
            pd.DataFrame(pareto_X,columns=X.columns),pareto_metrics
        ],axis=1)
        pareto_df.insert(0,"candidate",[f"CF_{j+1}" for j in range(len(pareto_df))])
        valid_front = pareto_df[pareto_df["validity"]]
        instance_results["nsga2_result_3obj"] = {
            "initial": population_,
            "final_metrics": final_metrics,
            "pareto_X": pareto_X,
            "pareto_df": pareto_df,
            "history": pd.DataFrame(result.algorithm.callback.rows),
            "target_class": target_class,
            "parameters": {
                "population_size":int(pop_size),
                "generations": int(n_generations),
                "perturbation_scale": perturbation_scale,
                "crossover_probability": crossover_probabilities}
        }
        vf = valid_front[objective_names].to_numpy(dtype=float)
        if valid_front.empty:
            hypervolume = 0.0
        else:   
            ref_point = np.array([1.01,1,36])
            indicator = HV(ref_point=ref_point)
            hypervolume = indicator(vf)
            candidate = valid_front.loc[valid_front["proximity"].idxmax()]
            st.write({
                "seed": int(seed),
                "hypervolume": hypervolume,
            })
        instance_results["valid_front"].append(vf.copy())
        
        instance_results["arr_hv"].append(hypervolume)
        instance_results["arr_popSize"].append(int(pop_size))
        instance_results["arr_crossoverProb"].append(crossover_probabilities)
        instance_results["arr_pertubationScale"].append(perturbation_scale)
        instance_results["time_second"].append(time_seconds)
    if "nsga2_result_3obj" in instance_results:
        st.subheader("Initial population")
        st.dataframe(pd.DataFrame(instance_results["nsga2_result_3obj"]["initial"],columns=X.columns),use_container_width=True)

    if run_nsga2_30seed:
        num_seed = 30
        experiment_name = f"x0: {x0_id}, Exp{len(instance_results['experiment_runs'])+1}"
        parameters = {
            "populationSize":int(pop_size),
            "generations": int(n_generations),
            "crossoverProb":crossover_probabilities,
            "pertubationScale":perturbation_scale,
        }
        ref_point = np.array([1.01, 1 ,36])
        indicator = HV(ref_point=ref_point)
        problem = CounterfactualProblem(
                    model=model,x0=x0.values,target_class=target_class,domain=domain,
                    preprocessing=preprocessing,knn=knn,k=k,tau=tau,X_train=X_train
                )
        sampling = CostumSampling(domain=domain,perturbation_scale=perturbation_scale)
        run_rows = []
        best_run = None
        progress = st.progress(0.0)
        with st.spinner(f"running {experiment_name} with 30 seeds"):
            for seed_idx in range(num_seed):
                population_ = sampling._do(problem,int(pop_size),random_state=np.random.default_rng(seed_idx))
                algorithm = NSGA2(
                    pop_size=int(pop_size),
                    sampling=population_,
                    crossover=MixedCrossover(domain=domain,crossover_probabilities=crossover_probabilities),
                    mutation=ShapMutation(domain=domain,mutation_probabilities=mutation_probabilities,
                                            perturbation_scale=perturbation_scale),
                    repair=DomainRepair(domain),
                    eliminate_duplicates=True
                    )
                start = perf_counter()
                result = minimize(
                            problem,algorithm,termination=("n_gen",int(n_generations)),
                            seed=seed_idx, callback= EvolutionHistory(), verbose=False
                        )
            
                time_seconds = perf_counter()-start
                final_population = result.pop.get("X")
                final_metrics = problem.get_metrics(final_population)
                feasible = final_metrics[["plausible","domain_valid"]].all(axis=1).to_numpy()
                feasible_indices = np.flatnonzero(feasible)

                if len(feasible_indices):
                    objectives=final_metrics.loc[feasible,["target_loss","proximity","sparsity"]].to_numpy()
                    front = NonDominatedSorting().do(objectives,only_non_dominated_front=True)
                    pareto_indices=feasible_indices[front]
                    pareto_indices=pareto_indices[np.argsort(final_metrics.iloc[pareto_indices]["proximity"])]
                else:
                    pareto_indices=np.array([],dtype=int)

                pareto_X = final_population[pareto_indices]
                pareto_metrics = final_metrics.iloc[pareto_indices].reset_index(drop=True)
                pareto_df = pd.concat([
                    pd.DataFrame(pareto_X,columns=X.columns),
                    pareto_metrics
                ],axis=1)
                pareto_df.insert(0,"candidate",[f"CF_{j+1}"for j in range(len(pareto_df))])
                valid_front=pareto_df[pareto_df["validity"]]

                vf=valid_front[objective_names].to_numpy(dtype=float)
                inside_reference = np.all(vf<ref_point,axis=1)
                if inside_reference.any():
                    hypervolume=indicator(vf)
                else:
                    hypervolume=0.0

                run_rows.append({
                    "experiment":experiment_name,
                    "seed":seed_idx,
                    "population_size":parameters["populationSize"],
                    "generations":parameters["generations"],
                    "crossover_prob":parameters["crossoverProb"],
                    "pertubation_scale":parameters["pertubationScale"],
                    "hypervolume":hypervolume,
                    "time":time_seconds
                })
                if best_run is None or hypervolume>best_run["hypervolume"]:
                    best_run={
                        "seed":seed_idx,
                        "hypervolume":hypervolume,
                        "initial":population_.copy(),
                        "final_metrics":final_metrics.copy(),
                        "pareto_df":pareto_df.copy(),
                        "pareto_X":pareto_X.copy(),
                        "valid_front":valid_front.copy(),
                        "history":pd.DataFrame(result.algorithm.callback.rows),
                        "target_class":target_class,
                        "parameters":parameters.copy(),
                        "target_class":target_class
                    }
                progress.progress((seed_idx+1)/num_seed)

            instance_results["experiment_runs"].append({
                "experiment":experiment_name,
                "parameters":parameters.copy(),
                "reference_point":ref_point,
                "x0":x0.copy(),
                "target_class":target_class,
                "runs":run_rows,
                "best":best_run
            })
            
            instance_results["nsga2_result_3obj"]=best_run
            
            st.success("finish running 30 seeds")


            

with tab5:
    st.caption(f"Selected x0: dataset row {x0_id}")
    
    # st.subheader("Constraint-feasible Pareto front")
    if "nsga2_result_3obj" not in instance_results:
        st.info("Open Counterfactuals and click Run NSGA-II.")
    else:
        saved = instance_results["nsga2_result_3obj"]
        pareto_df = saved["pareto_df"]
        final_metrics = saved["final_metrics"]
        st.write("Target:",encoder.inverse_transform([saved["target_class"]])[0])
        # st.write("Run parameters:",saved["parameters"],"Seed:",saved["seed"])
        # st.caption("This is an approximate Pareto front from the final population. Three minimized objectives: target loss, Gower-MAD proximity and sparsity. Feasible means domain + KNN; check validity for target-class success. Path feasibility is not evaluated here.")
        valid_front = pareto_df.loc[pareto_df["validity"]]
        if pareto_df.empty:
            st.warning("No candidate satisfies KNN plausibility and feature-domain rules. No feasible Pareto front was found in this run.")
        else:

            st.success(f"{len(pareto_df)} non-dominated candidates.")
            st.dataframe(pareto_df,use_container_width=True)
            st.write(f"Target-valid candidates on this front: {len(valid_front)} / {len(pareto_df)}")
            if valid_front.empty:
                st.warning("The front contains no target-valid counterfactual in this run.")
            # Non-dominance is computed in all three objectives, not in this 2D projection.
            fig,ax = plt.subplots(figsize=(8,4))
            points = ax.scatter(valid_front["proximity"],valid_front["target_loss"],
                                c=valid_front["sparsity"],cmap="viridis",s=50)
            fig.colorbar(points,ax=ax,label="Sparsity (changed features)")
            ax.set_xlabel("Gower-MAD proximity")
            ax.set_ylabel("Target loss (1 - target probability)")
            ax.set_title("Projection of the three-objective Pareto front")
            ax.grid(alpha=0.2)
            st.pyplot(fig)
            plt.close(fig)
            fig = px.scatter_3d(
                valid_front,
                x="proximity",
                y="target_loss",
                z="sparsity",
                color="sparsity",
                color_continuous_scale="Viridis",
                hover_name="candidate",
                labels={
                    "proximity": "Proximity",
                    "target_loss": "Target loss",
                    "sparsity": "Sparsity",
                },
                title="Three-objective Pareto front",
            )

            fig.update_traces(marker=dict(size=3, opacity=0.85))

            axis_style = dict(
                showbackground=True,
                backgroundcolor="white",
                showgrid=True,
                gridcolor="#bdbdbd",
                showline=True,
                linecolor="#555555",
                ticks="outside",
                nticks=5,
            )

            fig.update_layout(
                template="plotly_white",
                height=620,
                margin=dict(l=10, r=10, t=55, b=10),
                scene=dict(
                    xaxis=axis_style,
                    yaxis=axis_style,
                    zaxis=axis_style,
                    aspectmode="cube",
                    camera=dict(
                        eye=dict(x=1.5, y=1.8, z=1.2),
                        projection=dict(type="orthographic"),
                    ),
                ),
            )

            st.plotly_chart(fig, use_container_width=True)

         
            st.subheader("Target-valid subset of the Pareto front")
            st.dataframe(valid_front,use_container_width=True)
            st.subheader("Feasible paths to Pareto candidates")
            edge_percentile = st.number_input(
                "Maximum edge distance percentile (training KNN edges)",
                min_value=1, max_value=100, value=95, step=1
            )
            max_edge_distance = np.percentile(distances_train, edge_percentile)
            ranking = feasiblePath(
                pareto_df, X_train, domain, preprocessing, k,
                mean_knn_distances, tau, max_edge_distance
            )
            display_columns = [
                "rank", "candidate", "has_feasible_path", "feasible_path",
                "n_steps", "feasible_path_cost", "target_probability",
                "target_loss", "proximity", "sparsity"
            ]
            st.dataframe(ranking[display_columns], use_container_width=True)
            st.write(f"Candidates with a feasible path: {ranking['has_feasible_path'].sum()}/{len(ranking)}")

            # import plotly.graph_objects as go
            # from plotly.colors import sample_colorscale
            # from scipy.sparse import issparse

            # st.subheader("Counterfactuals and feasible paths on the KNN graph")

            # def project_to_knn_plot(scaled):
            #     # The original PCA plot uses a dense feature matrix.
            #     matrix = scaled.toarray() if issparse(scaled) else scaled
            #     return pca.transform(matrix)[:, :2]

            # train_scaled = preprocessing.transform(X_train)
            # train_xy = project_to_knn_plot(train_scaled)

            # x0_frame = x0.to_frame().T.loc[:, X_train.columns]
            # x0_xy = project_to_knn_plot(preprocessing.transform(x0_frame))[0]

            # fig = go.Figure()

            # # Query the fitted training graph. With X omitted, sklearn excludes
            # # each training row from its own neighbour list.
            # neighbours = knn.kneighbors(n_neighbors=k, return_distance=False)
            # edges = {
            #     (min(i, int(j)), max(i, int(j)))
            #     for i, row in enumerate(neighbours)
            #     for j in row
            # }

            # edge_x, edge_y = [], []
            # for i, j in edges:
            #     edge_x.extend([train_xy[i, 0], train_xy[j, 0], None])
            #     edge_y.extend([train_xy[i, 1], train_xy[j, 1], None])

            # fig.add_trace(go.Scattergl(
            #     x=edge_x, y=edge_y,
            #     mode="lines",
            #     name="Training KNN edges",
            #     line=dict(color="rgba(100,110,120,0.12)", width=0.6),
            #     hoverinfo="skip",
            # ))

            # # Match the class colours in your original KNN plot.
            # train_labels = encoder.inverse_transform(
            #     np.asarray(y_train).ravel().astype(int)
            # )
            # class_colours = {
            #     "Dropout": "#4169D1",
            #     "Enrolled": "#DF5555",
            #     "Graduate": "#29996A",
            # }
            # for label, colour in class_colours.items():
            #     mask = train_labels == label
            #     fig.add_trace(go.Scattergl(
            #         x=train_xy[mask, 0], y=train_xy[mask, 1],
            #         mode="markers", name=label,
            #         marker=dict(size=5, color=colour, opacity=0.6),
            #         text=X_train.index[mask].astype(str),
            #         hovertemplate="Training row %{text}<extra>%{fullData.name}</extra>",
            #     ))

            # if not valid_front.empty:
            #     cf_frame = valid_front.loc[:, X_train.columns]
            #     cf_scaled = preprocessing.transform(cf_frame)
            #     cf_xy = project_to_knn_plot(cf_scaled)
            #     cf_ids = valid_front["candidate"].astype(str).tolist()

            #     # Apply the local plausibility criterion before PCA projection.
            #     distances, _ = knn.kneighbors(cf_scaled, n_neighbors=k)
            #     mean_distance = distances.mean(axis=1)
            #     passes = mean_distance <= tau

            #     colours = sample_colorscale(
            #         "Turbo", np.linspace(0.05, 0.95, len(cf_ids)).tolist()
            #     )
            #     cf_position = {candidate: i for i, candidate in enumerate(cf_ids)}

            #     # Draw only the paths returned by feasiblePath().
            #     # Intermediate node IDs are integer positions in X_train.
            #     reachable = ranking.loc[
            #         ranking["has_feasible_path"], ["candidate", "feasible_path"]
            #     ]
            #     first_path = True
            #     for row in reachable.itertuples(index=False):
            #         candidate = str(row.candidate)
            #         if candidate not in cf_position:
            #             continue

            #         i = cf_position[candidate]
            #         nodes = row.feasible_path.split("→")
            #         positions = [int(node.strip()) for node in nodes[1:-1]]
            #         path_xy = np.vstack([x0_xy, train_xy[positions], cf_xy[i]])

            #         fig.add_trace(go.Scatter(
            #             x=path_xy[:, 0], y=path_xy[:, 1],
            #             mode="lines",
            #             name="Feasible paths", legendgroup="paths",
            #             showlegend=first_path,
            #             line=dict(color=colours[i], width=1.8),
            #             text=[row.feasible_path] * len(path_xy),
            #             hovertemplate="%{text}<extra></extra>",
            #         ))
            #         first_path = False

            #     fig.add_trace(go.Scatter(
            #         x=cf_xy[:, 0], y=cf_xy[:, 1],
            #         mode="markers", name="Counterfactuals",
            #         marker=dict(
            #             size=10, color=colours,
            #             symbol=["diamond" if ok else "x" for ok in passes],
            #             line=dict(color="#222222", width=0.8),
            #         ),
            #         text=cf_ids,
            #         customdata=list(zip(
            #             mean_distance,
            #             np.where(passes, "Pass", "Fail"),
            #         )),
            #         hovertemplate=(
            #             "%{text}<br>Mean KNN distance: %{customdata[0]:.3f}"
            #             "<br>Plausibility: %{customdata[1]}<extra></extra>"
            #         ),
            #     ))

            #     st.write(
            #         f"{passes.sum()} of {len(passes)} target-valid counterfactuals "
            #         f"satisfy the KNN plausibility criterion "
            #         f"(mean distance to {k} neighbours ≤ {tau:.3f})."
            #     )

            # fig.add_trace(go.Scatter(
            #     x=[x0_xy[0]], y=[x0_xy[1]],
            #     mode="markers+text", name="Original instance",
            #     text=["x₀"], textposition="top right",
            #     marker=dict(
            #         symbol="star", size=18, color="#FFD54A",
            #         line=dict(color="black", width=1.5),
            #     ),
            # ))

            # variance = 100 * pca.explained_variance_ratio_[:2]
            # fig.update_layout(
            #     dragmode="zoom",
            #     width=720,
            #     height=720,
            #     template="plotly_white",
            #     title="Training KNN graph with counterfactuals and feasible paths",
            #     xaxis_title=f"PC1 ({variance[0]:.1f}% explained variance)",
            #     yaxis_title=f"PC2 ({variance[1]:.1f}% explained variance)",
            # )
            # fig.update_yaxes(scaleanchor="x", scaleratio=1)
            # st.plotly_chart(fig, use_container_width=True)

            st.subheader("Feature changes from x0")
            selected_cf = st.selectbox("Candidate",range(len(pareto_df)),
                                      format_func=lambda j: pareto_df.iloc[j]["candidate"])
            values = saved["pareto_X"][selected_cf]
            changed = ~np.isclose(values,x0.values,atol=1e-8,rtol=0)
            st.dataframe(pd.DataFrame({"Feature": X.columns[changed],
                "x0": x0.values[changed],"counterfactual": values[changed]}),use_container_width=True)
        st.subheader("Final population evaluation")
        st.dataframe(final_metrics,use_container_width=True)
        st.subheader("Evolution history")
        st.dataframe(saved["history"],use_container_width=True)

with tab6:
    from sklearn.metrics.pairwise import euclidean_distances

    st.subheader("Training profiles and counterfactuals within one step of x₀")

    # Use the same fitted preprocessing and Euclidean metric as the KNN graph.
    x0_frame = x0.to_frame().T.loc[:, X_train.columns]
    x0_scaled = preprocessing.transform(x0_frame)

    groups = [
        ("Training profile", X_train, X_train.index),
        ("Counterfactual", valid_front, valid_front["candidate"]),
    ]

    plot_frames = []
    for point_type, frame, ids in groups:
        if frame.empty:
            continue

        scaled = preprocessing.transform(frame.loc[:, X_train.columns])
        distances = euclidean_distances(scaled, x0_scaled).ravel()

        rows = pd.DataFrame({
            "ID": np.asarray(ids).astype(str),
            "Type": point_type,
            "Distance from x₀": distances,
            "Boundary": np.where(
                distances <= max_edge_distance, "Inside", "Outside"
            ),
        })
        rows["Distance percentile within group"] = (
            rows["Distance from x₀"].rank(method="max", pct=True) * 100
        )
        plot_frames.append(rows)

    distance_df = pd.concat(plot_frames, ignore_index=True)

    import plotly.graph_objects as go
    from plotly.colors import sample_colorscale

    distance_fig = go.Figure()
    x_col = "Distance from x₀"
    y_col = "Distance percentile within group"

    # Training profiles retain their inside/outside colours.
    training = distance_df.loc[distance_df["Type"] == "Training profile"]
    for boundary, colour in [("Inside", "#17826a"), ("Outside", "#C05621")]:
        group = training.loc[training["Boundary"] == boundary]
        if group.empty:
            continue

        distance_fig.add_trace(go.Scatter(
            x=group[x_col],
            y=group[y_col],
            mode="markers",
            name=f"Training · {boundary.lower()}",
            text=group["ID"],
            marker=dict(symbol="circle", size=5, color=colour, opacity=0.65),
            hovertemplate=(
                "Training profile %{text}<br>"
                "Distance from x₀: %{x:.4f}<br>"
                "Training percentile: %{y:.1f}%<extra></extra>"
            ),
        ))

    # Assign one colour per candidate ID and keep a single CF legend entry.
    cf = distance_df.loc[distance_df["Type"] == "Counterfactual"]
    if not cf.empty:
        ids = sorted(cf["ID"].unique())
        colours = sample_colorscale(
            "Turbo", np.linspace(0.05, 0.95, len(ids)).tolist()
        )
        colour_by_id = dict(zip(ids, colours))

        distance_fig.add_trace(go.Scatter(
            x=cf[x_col],
            y=cf[y_col],
            mode="markers",
            name="Counterfactuals",
            text=cf["ID"],
            customdata=cf["Boundary"],
            marker=dict(
                symbol="diamond",
                size=9,
                color=cf["ID"].map(colour_by_id).tolist(),
                line=dict(color="#333333", width=0.6),
            ),
            hovertemplate=(
                "%{text}<br>"
                "Distance from x₀: %{x:.4f}<br>"
                "CF percentile: %{y:.1f}%<br>"
                "%{customdata} distance limit<extra></extra>"
            ),
        ))

    # x₀ has distance zero. Its baseline position is for display only.
    distance_fig.add_trace(go.Scatter(
        x=[0],
        y=[0],
        mode="markers+text",
        name="Original instance",
        text=["x₀"],
        textposition="top right",
        marker=dict(symbol="star", size=17, color="black"),
        hovertemplate="Original instance x₀<br>Distance: 0<extra></extra>",
    ))

    distance_fig.add_vline(
        x=float(max_edge_distance),
        line_dash="dash",
        line_color="#333333",
        annotation_text=f"Maximum edge distance = {max_edge_distance:.3f}",
        annotation_position="top right",
    )
    distance_fig.update_layout(
        template="plotly_white",
        title="Direct distance from x₀ to training profiles and counterfactuals",
        xaxis_title=x_col,
        yaxis_title=y_col,
        yaxis_ticksuffix="%",
    )
    # feasiblePath uses integer positions in X_train for graph nodes.
    # The plot uses X_train.index as the training profile's displayed ID.
    training_points = training.set_index("ID")
    cf_points = cf.set_index("ID")

    reachable = ranking.loc[
        ranking["has_feasible_path"], ["candidate", "feasible_path"]
    ]

    path_traces = []
    for row in reachable.itertuples(index=False):
        candidate = str(row.candidate)
        if candidate not in cf_points.index:
            continue

        # Example: "x0 → 1681 → 203 → CF_12"
        nodes = [node.strip() for node in row.feasible_path.split("→")]
        path_x = [0.0]
        path_y = [0.0]
        path_labels = ["x₀"]

        for node in nodes[1:-1]:
            position = int(node)
            profile_id = str(X_train.index[position])
            point = training_points.loc[profile_id]

            path_x.append(point[x_col])
            path_y.append(point[y_col])
            path_labels.append(f"Training profile {profile_id}")

        endpoint = cf_points.loc[candidate]
        path_x.append(endpoint[x_col])
        path_y.append(endpoint[y_col])
        path_labels.append(candidate)

        path_traces.append(go.Scatter(
            x=path_x,
            y=path_y,
            mode="lines",
            name=f"Path to {candidate}",
            legendgroup="feasible_paths",
            showlegend=False,
            line=dict(color=colour_by_id[candidate], width=1.6),
            opacity=0.65,
            text=path_labels,
            hovertemplate=(
                f"Path to {candidate}<br>"
                "%{text}<br>Distance from x₀: %{x:.4f}<extra></extra>"
            ),
        ))

    if path_traces:
        # One legend entry toggles all paths. Draw lines behind the markers.
        path_traces[0].update(name="Feasible paths", showlegend=True)
        marker_count = len(distance_fig.data)
        distance_fig.add_traces(path_traces)
        distance_fig.data = (
            distance_fig.data[marker_count:] + distance_fig.data[:marker_count]
        )
    else:
        st.caption("No plotted counterfactual has a feasible path from x₀.")
    st.plotly_chart(distance_fig, use_container_width=True)
    st.subheader("Counterfactuals and feasible paths on the KNN graph")
    def project_to_knn_plot(scaled):
        # The original PCA plot uses a dense feature matrix.
        matrix = scaled.toarray() if issparse(scaled) else scaled
        return pca.transform(matrix)[:, :2]

    train_scaled = preprocessing.transform(X_train)
    train_xy = project_to_knn_plot(train_scaled)

    x0_frame = x0.to_frame().T.loc[:, X_train.columns]
    x0_xy = project_to_knn_plot(preprocessing.transform(x0_frame))[0]

    fig = go.Figure()

    # Query the fitted training graph. With X omitted, sklearn excludes
    # each training row from its own neighbour list.
    neighbours = knn.kneighbors(n_neighbors=k, return_distance=False)
    edges = {
        (min(i, int(j)), max(i, int(j)))
        for i, row in enumerate(neighbours)
        for j in row
    }

    edge_x, edge_y = [], []
    for i, j in edges:
        edge_x.extend([train_xy[i, 0], train_xy[j, 0], None])
        edge_y.extend([train_xy[i, 1], train_xy[j, 1], None])

    fig.add_trace(go.Scattergl(
        x=edge_x, y=edge_y,
        mode="lines",
        name="Training KNN edges",
        line=dict(color="rgba(100,110,120,0.12)", width=0.6),
        hoverinfo="skip",
    ))

    # Match the class colours in your original KNN plot.
    train_labels = encoder.inverse_transform(
        np.asarray(y_train).ravel().astype(int)
    )
    class_colours = {
        "Dropout": "#4169D1",
        "Enrolled": "#DF5555",
        "Graduate": "#29996A",
    }
    for label, colour in class_colours.items():
        mask = train_labels == label
        fig.add_trace(go.Scattergl(
            x=train_xy[mask, 0], y=train_xy[mask, 1],
            mode="markers", name=label,
            marker=dict(size=5, color=colour, opacity=0.6),
            text=X_train.index[mask].astype(str),
            hovertemplate="Training row %{text}<extra>%{fullData.name}</extra>",
        ))

    if not valid_front.empty:
        cf_frame = valid_front.loc[:, X_train.columns]
        cf_scaled = preprocessing.transform(cf_frame)
        cf_xy = project_to_knn_plot(cf_scaled)
        cf_ids = valid_front["candidate"].astype(str).tolist()

        # Apply the local plausibility criterion before PCA projection.
        distances, _ = knn.kneighbors(cf_scaled, n_neighbors=k)
        mean_distance = distances.mean(axis=1)
        passes = mean_distance <= tau

        colours = sample_colorscale(
            "Turbo", np.linspace(0.05, 0.95, len(cf_ids)).tolist()
        )
        cf_position = {candidate: i for i, candidate in enumerate(cf_ids)}

        # Draw only the paths returned by feasiblePath().
        # Intermediate node IDs are integer positions in X_train.
        reachable = ranking.loc[
            ranking["has_feasible_path"], ["candidate", "feasible_path"]
        ]
        first_path = True
        for row in reachable.itertuples(index=False):
            candidate = str(row.candidate)
            if candidate not in cf_position:
                continue

            i = cf_position[candidate]
            nodes = row.feasible_path.split("→")
            positions = [int(node.strip()) for node in nodes[1:-1]]
            path_xy = np.vstack([x0_xy, train_xy[positions], cf_xy[i]])

            fig.add_trace(go.Scatter(
                x=path_xy[:, 0], y=path_xy[:, 1],
                mode="lines",
                name="Feasible paths", legendgroup="paths",
                showlegend=first_path,
                line=dict(color=colours[i], width=1.8),
                text=[row.feasible_path] * len(path_xy),
                hovertemplate="%{text}<extra></extra>",
            ))
            first_path = False

        fig.add_trace(go.Scatter(
            x=cf_xy[:, 0], y=cf_xy[:, 1],
            mode="markers", name="Counterfactuals",
            marker=dict(
                size=10, color=colours,
                symbol=["diamond" if ok else "x" for ok in passes],
                line=dict(color="#222222", width=0.8),
            ),
            text=cf_ids,
            customdata=list(zip(
                mean_distance,
                np.where(passes, "Pass", "Fail"),
            )),
            hovertemplate=(
                "%{text}<br>Mean KNN distance: %{customdata[0]:.3f}"
                "<br>Plausibility: %{customdata[1]}<extra></extra>"
            ),
        ))

        st.write(
            f"{passes.sum()} of {len(passes)} target-valid counterfactuals "
            f"satisfy the KNN plausibility criterion "
            f"(mean distance to {k} neighbours ≤ {tau:.3f})."
        )

    fig.add_trace(go.Scatter(
        x=[x0_xy[0]], y=[x0_xy[1]],
        mode="markers+text", name="Original instance",
        text=["x₀"], textposition="top right",
        marker=dict(
            symbol="star", size=18, color="#FFD54A",
            line=dict(color="black", width=1.5),
        ),
    ))

    variance = 100 * pca.explained_variance_ratio_[:2]
    fig.update_layout(
        dragmode="zoom",
        width=720,
        height=720,
        template="plotly_white",
        title="Training KNN graph with counterfactuals and feasible paths",
        xaxis_title=f"PC1 ({variance[0]:.1f}% explained variance)",
        yaxis_title=f"PC2 ({variance[1]:.1f}% explained variance)",
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    st.plotly_chart(fig, use_container_width=True)
    


with tab7:
    experiments = instance_results.get("experiment_runs", [])
    results_df = pd.DataFrame([
        row
        for experiment in experiments
        for row in experiment["runs"]
    ])
    

    if results_df.empty:
        st.info("dataframe expriment is empty")
    else:
   
        plot_df = results_df.copy()

        group_cols = ["population_size", "crossover_prob", "pertubation_scale"]
        category_orders = {}

        for col in group_cols:
            values = pd.to_numeric(plot_df[col], errors="raise")
            category_orders[col] = [str(v) for v in sorted(values.unique())]
            plot_df[col] = values.astype(str)

        fig = px.box(
            plot_df,
            x="population_size",
            y="hypervolume",
            color="crossover_prob",
            facet_col="pertubation_scale",
            boxmode="group",
            category_orders=category_orders,
            color_discrete_sequence=["#0072B2", "#E64D00", "#009E73", "#46036A"],
            hover_data=["seed", "generations", "time"],
            labels={
                "population_size": "Population size",
                "hypervolume": "HV (shared reference)",
                "crossover_prob": "Crossover probability",
                "pertubation_scale": "Perturbation scale",
                "time": "Time (s)",
            },
        )

        fig.update_xaxes(type="category")
        st.plotly_chart(fig, use_container_width=True)
    #     experiment_order = (
    #     results_df["experiment"].drop_duplicates().tolist()
    # )  

    #     fig = px.box(
    #         results_df,
    #         x="experiment",
    #         y="hypervolume",
    #         # points="all",
    #         hover_data=[
    #             "seed",
    #             "population_size",
    #             "generations",
    #             "crossover_prob",
    #             "pertubation_scale",
    #             "time",
    #         ],
    #         category_orders={
    #             "experiment": experiment_order,
    #         },
    #         labels={
    #             "experiment": "Experiment",
    #             "hypervolume": "HV (shared reference)",
    #             "population_size": "Population size",
    #             "crossover_prob": "Crossover probability",
    #             "pertubation_scale": "Perturbation scale",
    #             "time": "Time (s)",
    #         },
    #         order = "population_size",
    #         palette = "colorblind"
    # )

        # fig.update_xaxes(type="category")

        # st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        results_df,
        hide_index=True,
        use_container_width=True,
    )


with tab8:
    experiments = instance_results["experiment_runs"]

    if not experiments:
        st.info("Run an experiment with 30 seeds first.")
    else:
        for experiment in experiments:
            best = experiment["best"]
            best_front = best["valid_front"]

            title = (
                f"{experiment['experiment']} — "
                f"seed {best['seed']} — "
                f"HV {best['hypervolume']:.6f}"
            )

            with st.expander(title, expanded=True):
                st.write(best["parameters"])

                if best["hypervolume"] == 0.0:
                    st.info(
                        "All 30 seeds have HV = 0. "
                        "The first seed is displayed."
                    )

                if best_front.empty:
                    st.warning(
                        "This run has no target-valid candidate "
                        "on its Pareto front."
                    )
                else:
                    st.dataframe(
                        best_front,
                        hide_index=True,
                        use_container_width=True,
                    )
                    col1, col2 = st.columns(2)
                    with col1:
                        fig,ax = plt.subplots(figsize=(8,4))
                        points = ax.scatter(best_front["proximity"],best_front["target_loss"],
                                            c=best_front["sparsity"],cmap="viridis",s=50)
                        fig.colorbar(points,ax=ax,label="Sparsity (changed features)")
                        ax.set_xlabel("Gower-MAD proximity")
                        ax.set_ylabel("Target loss (1 - target probability)")
                        ax.set_title("Projection of the three-objective Pareto front")
                        ax.grid(alpha=0.2)
                        fig.savefig(f"results/{experiment["experiment"]}.png", dpi=300,bbox_inches="tight")
                        st.pyplot(fig)
                        plt.close(fig)
                    with col2:
                        fig = px.scatter_3d(
                            best_front,
                            x="proximity",
                            y="target_loss",
                            z="sparsity",
                            color="sparsity",
                            hover_name="candidate",
                            color_continuous_scale="Viridis",
                            labels={
                                "proximity": "Gower-MAD proximity",
                                "target_loss": "Target loss",
                                "sparsity": "Changed features",
                            },
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True,
                            key=f"best_front_{experiment['experiment']}",
                        )
                    with open(f"results/{experiment['experiment']}.txt","w", encoding="utf-8") as file:
                        file.write(f"Experiment: {experiment["experiment"]}\n")
                        file.write(f"seed: {best['seed']}\n")
                        file.write(f"HV: {best['hypervolume']:.6f}\n")
                        file.write(f"target-valid candidate{len(valid_front)}/{len(pareto_df)}\n")
                        for name, value in best["parameters"].items():
                            file.write(f"{name} : {value} \n")
                
