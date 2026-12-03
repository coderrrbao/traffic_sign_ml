from sklearn.svm import SVC


def build_svm(C=10.0, kernel='rbf', random_state=42, cache_size=512):
    return SVC(
        C=C,
        kernel=kernel,
        class_weight='balanced',
        cache_size=cache_size,
        random_state=random_state,
    )