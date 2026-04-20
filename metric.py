"""
PROM MATCHER V2 - STANDALONE MODULE
-----------------------------------
This is the standalone Python version of the Prom Matching V2 algorithm.
It accurately processes the 52-factor psychological dataset, filters incompatibilities, 
executes the PCA compression, and applies Anxious-Avoidant / Values cross-penalties.

HOW TO USE IT IN OTHER SCRIPTS:
-------------------------------
1. Place this file in the same directory as your script.
2. Import the functions you need to retrieve matrices or calculate distances:

    from prom_matcher import get_distance, explain_v2_match, df

    # Example 1: Look up a specific distance between two user row IDs (Index)
    person_a, person_b = 2, 10
    dist = get_distance(person_a, person_b)
    
    print(f"Distance between {df.iloc[person_a]['Name']} and {df.iloc[person_b]['Name']}: {dist}")
    # (Note: A distance of 9999.0 indicates extreme incompatibility / hard-filter blocking)

    # Example 2: Ask the Interpretability engine WHY they got that score
    print("Match Breakdown:", explain_v2_match(person_a, person_b))

"""

import pandas as pd
import numpy as np
import networkx as nx
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. DATA LOADING & HARD FILTERS
# ==========================================
df = pd.read_csv('maindata.csv')
N = len(df)

def compatible(row_a, row_b):
    a_gender = row_a['Gender']
    b_gender = row_b['Gender']
    col_orient = 'Sexual Orientation (you are interested in dating people who identify as...)'
    a_orient = str(row_a[col_orient]).split(', ')
    b_orient = str(row_b[col_orient]).split(', ')
    return (b_gender in a_orient) and (a_gender in b_orient)

substance_cols = [
    "I'm comfortable with a partner who drinks alcohol.",
    "I'm comfortable with a partner who smokes.",
    "I'm comfortable with a partner who does drugs."
]

def check_dealbreakers(row_a, row_b):
    for col in substance_cols:
        val_a, val_b = row_a[col], row_b[col]
        if (val_a <= 2 and val_b >= 8) or (val_b <= 2 and val_a >= 8):
            return True
    return False

# ==========================================
# 2. FEATURE ENGINEERING & DIMENSIONALITY
# ==========================================
feat_cols = df.select_dtypes(include='number').columns

imputed_flags = df[feat_cols].isna().astype(int)
imputed_flags.columns = [f"{col}_imputed" for col in feat_cols]
df = pd.concat([df, imputed_flags], axis=1)
df[feat_cols] = df[feat_cols].fillna(df[feat_cols].mean()) / 10.0

dimensions = {
    'Attachment style': [
        "I get uncomfortable when someone I'm dating needs a lot of emotional reassurance from me.",
        "In a relationship, I need a good amount of alone time even if things are going great.",
        "I feel secure in a relationship even if my partner doesn't text back immediately.",
        "I'm comfortable sharing personal struggles and vulnerabilities with a romantic partner."
    ],
    'Love language': [
        "When I care about someone, I show it mostly through doing things for them (acts of service).",
        "I feel most appreciated when someone gives me their full, undivided attention.",
        "Receiving small gifts or thoughtful surprises from a partner means a lot to me.",
        "Verbal affirmations (\"I like you,\" \"you're great at that\") from a partner are very important to me.",
        "I'm comfortable with a high degree of physical affection (hugging, holding hands, etc.) from a romantic partner."
    ],
    'Social energy': [
        "I prefer cozy nights in over going out and socializing.",
        "I love attending high-energy events like concerts, festivals, or parties.",
        "I enjoy taking spontaneous trips, even if it means postponing responsibilities.",
        "I enjoy lazy days with no plans or responsibilities.",
        "I love planning and hosting gatherings or parties."
    ],
    'Values & beliefs': [
        "It would be a significant strain if someone I'm dating held strong political or social views opposite to my own.",
        "I have strong religious or spiritual beliefs.",
        "I try to live sustainably and minimize my impact on the planet.",
        "Social activism and making a difference are important to me.",
        "I believe billionaires should not exist."
    ],
    'Communication style': [
        "When something is bothering me in a relationship, I prefer to address it directly, even if it leads to conflict.",
        "I appreciate direct, blunt feedback, even if it's critical.",
        "When my partner is upset, my first instinct is to offer practical solutions rather than just emotional support.",
        "I'm comfortable with my partner venting to me about their problems regularly."
    ],
    'Ambition & lifestyle': [
        "I am highly goal-oriented in my studies or career.",
        "I like making long-term plans for my future.",
        "Financial stability is more important to me than chasing passion projects.",
        "I prioritize work-life balance over professional ambition.",
        "I\u2019m a night owl."
    ],
    'Fun & personality': [
        "I enjoy dark humor and sarcasm.",
        "I enjoy memes and internet humor.",
        "I find thrill-seeking activities (e.g., roller coasters, daring challenges) exciting.",
        "I'm always excited to try exotic and unusual foods.",
        "I enjoy following and discussing pop culture (TV shows, movies, music).",
        "I enjoy playful teasing and harmless pranks.",
        "I like playing games that encourage sharing personal thoughts and feelings (e.g., \"Never Have I Ever\")."
    ]
}

dimension_weights = {
    'Values & beliefs':     0.25,
    'Attachment style':     0.20,
    'Social energy':        0.18,
    'Communication style':  0.15,
    'Ambition & lifestyle': 0.12,
    'Love language':        0.06,
    'Fun & personality':    0.04,
}

# ==========================================
# 3. PCA & DISTANCE MATRIX COMPUTATION
# ==========================================
X = df[feat_cols].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

weights_list = []
for col in feat_cols:
    w = 1.0
    for dim, cols in dimensions.items():
        if col in cols:
            w = dimension_weights[dim]
            break
    weights_list.append(w)
weights_array = np.array(weights_list)

X_weighted = X_scaled * weights_array
pca = PCA(n_components=10, random_state=42)
X_latent = pca.fit_transform(X_weighted)

idx_anx_trigger = list(feat_cols).index("I feel secure in a relationship even if my partner doesn't text back immediately.")
idx_avoid_trigger = list(feat_cols).index("I get uncomfortable when someone I'm dating needs a lot of emotional reassurance from me.")
idx_political_strain = list(feat_cols).index("It would be a significant strain if someone I'm dating held strong political or social views opposite to my own.")
idx_initiate = list(feat_cols).index("If matched with someone, I would be the one to send the first message to make plans.")
idx_respond = list(feat_cols).index("I typically respond to messages quickly.")

def evaluate_psychological_nuance(i, j):
    A = df.iloc[i]
    B = df.iloc[j]
    penalty_bonus = 0.0
    
    a_anxious = 1.0 - A[feat_cols[idx_anx_trigger]]
    b_anxious = 1.0 - B[feat_cols[idx_anx_trigger]]
    a_avoidant = A[feat_cols[idx_avoid_trigger]]
    b_avoidant = B[feat_cols[idx_avoid_trigger]]
    
    if (a_anxious > 0.7 and b_avoidant > 0.7) or (b_anxious > 0.7 and a_avoidant > 0.7):
        penalty_bonus += 3.0
        
    strain_factor = (A[feat_cols[idx_political_strain]] + B[feat_cols[idx_political_strain]]) / 2.0
    if strain_factor > 0.6:
        penalty_bonus += 1.5 * strain_factor
        
    comp_score = (A[feat_cols[idx_initiate]] + B[feat_cols[idx_respond]] + B[feat_cols[idx_initiate]] + A[feat_cols[idx_respond]]) / 4.0
    penalty_bonus -= comp_score * 0.20
    
    return penalty_bonus

# Global Distance Matrix 'D'
D = np.full((N, N), 9999.0)
for i in range(N):
    for j in range(i+1, N):
        if compatible(df.iloc[i], df.iloc[j]) and not check_dealbreakers(df.iloc[i], df.iloc[j]):
            base_dist = np.linalg.norm(X_latent[i] - X_latent[j])
            dynamic_factor = evaluate_psychological_nuance(i, j)
            final_dist = max(0.0, base_dist + dynamic_factor)
            D[i, j] = final_dist
            D[j, i] = final_dist

# ==========================================
# 4. EXPORTED UTILITY FUNCTIONS
# ==========================================

def get_distance(user_id1, user_id2):
    """
    Returns the exact psychological and mathematically scaled distance between two users.
    Args:
        user_id1 (int): The row index of the first person in the dataset.
        user_id2 (int): The row index of the second person in the dataset.
        
    Returns:
        float: The exact numeric distance constraint. 9999.0 represents extreme dealbreakers.
    """
    if user_id1 < 0 or user_id1 >= N or user_id2 < 0 or user_id2 >= N:
        raise ValueError("Invalid user IDs. (Must be within range 0 to N-1)")
        
    if user_id1 == user_id2:
        return 0.0
        
    return D[user_id1, user_id2]

def explain_v2_match(user_id1, user_id2):
    """
    Generates a list of strings explaining why the algorithm evaluated them this way.
    """
    A = df.iloc[user_id1]
    B = df.iloc[user_id2]
    reasons = []
    
    for dim_name, cols in dimensions.items():
        a_v = A[cols].values
        b_v = B[cols].values
        agreement = 1 - np.mean(np.abs(a_v - b_v))
        if agreement > 0.8:
            reasons.append(f"Strong alignment on {dim_name}")
        elif agreement < 0.3:
            reasons.append(f"Difference in {dim_name}")
            
    a_anxious = 1.0 - A[feat_cols[idx_anx_trigger]]
    a_avoidant = A[feat_cols[idx_avoid_trigger]]
    b_anxious = 1.0 - B[feat_cols[idx_anx_trigger]]
    b_avoidant = B[feat_cols[idx_avoid_trigger]]
    
    if (a_anxious > 0.6 and a_avoidant < 0.4 and b_anxious > 0.6) or (b_anxious > 0.6 and b_avoidant < 0.4 and a_anxious > 0.6):
        reasons.append("Both highly Anxious (May require elevated communication!)")
    elif (a_avoidant > 0.6 and a_anxious < 0.4 and b_avoidant > 0.6) or (b_avoidant > 0.6 and b_anxious < 0.4 and a_avoidant > 0.6):
        reasons.append("Both highly Avoidant (Will appreciate joint independence!)")
        
    comp_score = (A[feat_cols[idx_initiate]] + B[feat_cols[idx_respond]] + B[feat_cols[idx_initiate]] + A[feat_cols[idx_respond]]) / 4.0
    if comp_score > 0.75:
        reasons.append("Great communication synergy (Initiator + Responder aligned)")
        
    return reasons if reasons else ["Moderate balanced alignment without extreme swings."]

def generate_match_preferences():
    results = []

    for i in range(N):
        person = df.iloc[i]
        name_email = f"{person['Name']}-{person['CMI email address']}"

        # Collect valid partners
        candidates = []
        for j in range(N):
            if i == j:
                continue

            dist = D[i, j]
            if dist < 9999.0:  # valid match
                partner = df.iloc[j]
                partner_id = f"{partner['Name']}-{partner['CMI email address']}"
                candidates.append((partner_id, dist))

        # Sort by distance (lower = better match)
        candidates.sort(key=lambda x: x[1])

        # Keep only ordered partner IDs
        ordered_partners = [c[0] for c in candidates]

        results.append((name_email, ordered_partners))

    return results


def save_to_txt(filename="input.txt"):
    matches = generate_match_preferences()

    with open(filename, "w", encoding="utf-8") as f:
        f.write("[")
        for i, (name, partners) in enumerate(matches):
            partners_str = "[" + ",".join(f'"{p}"' for p in partners) + "]"
            f.write(f'("{name}",{partners_str})')
            
            if i != len(matches) - 1:
                f.write(",")
        f.write("]")

if __name__ == "__main__":
    save_to_txt("input.txt")