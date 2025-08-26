# -*- coding: utf-8 -*-
"""
Social Network Analysis with Vectorized BFS
===========================================

This script demonstrates the creation of a simple social network,
visualizes it using NetworkX and Matplotlib, and implements a friend
recommendation system.

The main focus is on showcasing a high-performance, vectorized friend
recommendation algorithm using NumPy.
"""

# Library Imports
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import time
from contextlib import contextmanager
import random
import os

# --- Custom Exceptions ---
class UserAlreadyExistsError(Exception): pass
class UserNotFoundError(Exception): pass
class SelfFriendshipError(Exception): pass

# --- Base Classes ---
class User:
    """
    Represents a user in the social network with personal attributes and a friend list.

    Attributes:
        name (str): Username (unique identifier).
        age (int): The user's age.
        gender (str): The user's gender.
        email (str): The user's email address.
        bio (str): A short user description.
        friends (set): A set of usernames that are friends.
    """

    def __init__(self, name, age=None, gender=None, email=None, bio=""):
        self.name = name
        self.age = age
        self.gender = gender
        self.email = email
        self.bio = bio
        self.friends = set()

    def add_friend(self, other_user):
        """
        Adds a friend to the user's friend list.

        Args:
            other_user (User): The user object to add as a friend.
        """
        self.friends.add(other_user.name)

    def remove_friend(self, other_user_name):
        """
        Removes a friend from the user's friend list.

        Args:
            other_user_name (str): The username to remove.
        """
        self.friends.discard(other_user_name)

    def __repr__(self):
        return (f"User(name='{self.name}', age={self.age}, gender='{self.gender}', "
                f"email='{self.email}', friends={len(self.friends)})")

class SocialNetwork:
    '''Class to manage the social network'''
    def __init__(self):
        '''
        Initializes an empty social network with a dictionary for users and a
        graph for visualization.
        '''
        self.users = {}  # Key: name, value: User object
        self.graph = nx.Graph()

    def add_user(self, name, age=None, gender=None, email=None, bio=""):
        """
        Adds a new user to the social network with their attributes.
        """
        if name not in self.users:
            user = User(name, age, gender, email, bio)
            self.users[name] = user
            self.graph.add_node(name)
        else:
            raise UserAlreadyExistsError(f"The user '{name}' already exists.")

    def add_friendship(self, name1, name2):
        """
        Connects two users as friends in both directions.
        """
        if name1 not in self.users or name2 not in self.users:
            raise UserNotFoundError("Both users must exist to form a friendship.")

        self.users[name1].add_friend(self.users[name2])
        self.users[name2].add_friend(self.users[name1])
        self.graph.add_edge(name1, name2)


# --- Network Visualization ---
def visualize_graph(network, output_path="output/social_network_graph.png"):
    """
    Draws the social network graph using NetworkX and Matplotlib.
    """
    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    pos = nx.spring_layout(network.graph)
    plt.figure(figsize=(12, 8))
    nx.draw(network.graph, pos, with_labels=True, node_color='skyblue',
            node_size=1500, font_size=10, edge_color='gray')
    plt.title("Social Network")
    plt.savefig(output_path)
    plt.close()
    print(f"\nSocial network graph saved to: {output_path}")

# --- Main Simulation ---
def run_simulation():
    """
    Runs the full social network simulation and friend recommendation analysis.
    """
    network = SocialNetwork()

    user_names = [
        "Ana", "Luis", "Marta", "Carlos", "Elena", "Pedro", "Nico", "Laura", "Sofia", "Diego",
        "Valentina", "Tomas", "Camila", "Andres", "Fernanda", "Javier", "Pablo", "Daniela", "Cristobal", "Antonia",
        "Mateo", "Isabella", "Lucas", "Mia", "Leo", "Amelia", "Daniel", "Harper", "Martin", "Evelyn",
        "Gabriel", "Abigail", "David", "Emily", "Jose", "Elizabeth", "Adrian", "Mila", "Julian", "Ella",
        "Santiago", "Avery", "Sebastian", "Zoe", "Angel", "Lily", "Alejandro", "Aria", "Juan", "Scarlett"
    ]
    genders = ["Female", "Male"]

    for name in user_names:
        age = random.randint(18, 60)
        gender = random.choice(genders)
        email = f"{name.lower()}@example.com"
        bio = f"Hello, I'm {name} and I enjoy science and music."
        network.add_user(name, age=age, gender=gender, email=email, bio=bio)
        print(f"{name} has been added to the social network.")

    user_ana = network.users["Ana"]
    print(f"\nAna's Information: {user_ana}")

    def create_random_connections(network, min_connections=10, max_connections=30):
        """
        Generates random connections between users in the social network.
        """
        users = list(network.users.keys())
        total_connections = random.randint(min_connections, max_connections)
        created_connections = set()

        while len(created_connections) < total_connections:
            u1, u2 = random.sample(users, 2)
            pair = tuple(sorted((u1, u2)))
            if pair not in created_connections and u1 != u2:
                try:
                    network.add_friendship(u1, u2)
                    created_connections.add(pair)
                    print(f"Connection created between: {u1} and {u2}")
                except Exception as e:
                    print(f"Error connecting {u1} and {u2}: {e}")

        print(f"\nTotal connections created: {len(created_connections)}")
        visualize_graph(network)

        ordered_names = list(network.users.keys())
        adj_matrix = nx.to_numpy_array(network.graph, nodelist=ordered_names, dtype=int)
        print("\nAdjacency matrix generated.")
        return adj_matrix, ordered_names

    adj_matrix, ordered_names = create_random_connections(network, min_connections=40, max_connections=100)

    @contextmanager
    def measure_time(message="Time"):
        """
        Context manager to measure and display the execution time of a code block.
        """
        start_time = time.time()
        yield
        print(f"{message}: {time.time() - start_time:.6f} s")

    # --- Vectorized BFS Implementation with NumPy ---
    def recommend_friends_vectorized(adj_matrix, user_idx, max_level=2):
        """
        Friend recommendation using a vectorized BFS algorithm with NumPy.
        """
        n = adj_matrix.shape[0]
        visited = np.zeros(n, dtype=bool)
        level = np.full(n, -1, dtype=np.int32)
        recommendations = np.zeros(n, dtype=np.int32)

        level[user_idx] = 0
        visited[user_idx] = True

        current_level_nodes = np.zeros(n, dtype=bool)
        current_level_nodes[user_idx] = True

        for current_level in range(max_level):
            neighbors = adj_matrix @ current_level_nodes.astype(np.int32) > 0
            new_nodes = neighbors & (~visited)
            recommendations[new_nodes] += 1
            level[new_nodes] = current_level + 1
            visited[new_nodes] = True
            current_level_nodes = new_nodes

        recommendations[user_idx] = 0
        return recommendations

    def display_recommendations(recommendations, names, base_user, top=5):
        """Displays the recommended users with their scores."""
        base_user_idx = names.index(base_user)
        direct_friends_indices = np.where(adj_matrix[base_user_idx] == 1)[0]
        
        recommendation_scores = {}
        for i, score in enumerate(recommendations):
            if score > 0 and i != base_user_idx and i not in direct_friends_indices:
                recommendation_scores[names[i]] = score

        sorted_recommendations = sorted(recommendation_scores.items(), key=lambda x: x[1], reverse=True)
        
        print(f"\nTop {top} recommendations for {base_user}:")
        if not sorted_recommendations:
            print("No new recommendations found.")
        for name, score in sorted_recommendations[:top]:
            print(f"- {name} (Score: {score})")

    # --- Run Analysis ---
    user_to_recommend = "Luis"
    print(f"\n--- Starting friend recommendation for {user_to_recommend} ---")

    try:
        user_idx = ordered_names.index(user_to_recommend)
    except ValueError:
        print(f"Error: User '{user_to_recommend}' not found in the network.")
        return

    # BFS with NumPy (Vectorized)
    with measure_time("Time BFS Vectorized"):
        recommendations_vec = recommend_friends_vectorized(adj_matrix, user_idx, max_level=2)

    print("\n--- Recommendation Results (BFS Vectorized) ---")
    display_recommendations(recommendations_vec, ordered_names, user_to_recommend)


if __name__ == "__main__":
    run_simulation()