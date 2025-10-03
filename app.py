import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load movies
movies = pd.read_csv('movies.csv')

# Prepare features
movies['genres_str'] = movies['genres'].apply(lambda x: x.replace('|', ' '))
count_vectorizer = CountVectorizer()
count_matrix = count_vectorizer.fit_transform(movies['genres_str'])

# Compute similarity
similarity_matrix = cosine_similarity(count_matrix, count_matrix)

# Recommendation function
def get_similar_movies(movie_title, n=5):
    idx = movies.index[movies['title'] == movie_title].tolist()[0]
    sim_scores = list(enumerate(similarity_matrix[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    recommended = [movies['title'][i[0]] for i in sim_scores[1:n+1]]
    return recommended

# Test
print(get_similar_movies('Toy Story (1995)'))
