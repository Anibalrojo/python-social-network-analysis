# -*- coding: utf-8 -*-
"""
Social Network Analysis and BFS Optimization
============================================

This script demonstrates the creation of a simple social network,
visualizes it using NetworkX and Matplotlib, and implements a friend
recommendation system based on a Breadth-First Search (BFS) algorithm.

The main focus is on comparing the performance of two BFS implementations:
1. A traditional loop-based approach accelerated with Numba.
2. A vectorized approach using NumPy for high-performance computation.
"""

# Library Imports
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from numba import njit
import time
from contextlib import contextmanager
import random
import os

# --- Custom Exceptions ---
"""
Before creating the classes for our social network, we will define
custom exceptions for specific error cases.
"""

class UserAlreadyExistsError(Exception): pass
class UserNotFoundError(Exception): pass
class SelfFriendshipError(Exception): pass

# --- Base Classes ---
"""
We will create the User and SocialNetwork classes.
"""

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

        Args:
            name (str): Unique username.
            age (int): The user's age.
            gender (str): The user's gender.
            email (str): The user's email address.
            bio (str): A short description or biography.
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
        Raises an error if either user does not exist.
        """
        if name1 not in self.users or name2 not in self.users:
            raise UserNotFoundError("Both users must exist to form a friendship.")

        # Create the bidirectional connection
        self.users[name1].add_friend(self.users[name2])
        self.users[name2].add_friend(self.users[name1])

        # Add the edge to the graph
        self.graph.add_edge(name1, name2)

"""
When creating these two classes, some SOLID principles of OOP were followed:
- S (Single Responsibility): Each class has only one responsibility. User models a person,
  SocialNetwork manages the network.
- O (Open/Closed): More classes can be added without modifying the existing ones, for example,
  by creating a PremiumUser or BannedUser class.
- L (Liskov Substitution): A subclass of User could be used in place of User, and the program's
  logic would not break.

## Function to Visualize the Network
Using Matplotlib and NetworkX, we can visualize the graph network that is generated
as more and more users and connections are added to the social network.
"""

# --- Network Visualization ---
def visualize_graph(network, output_path="output/social_network_graph.png"):
    """
    Draws the social network graph using NetworkX and Matplotlib.
    """
    # Ensure the output directory exists
    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    pos = nx.spring_layout(network.graph)
    plt.figure(figsize=(12, 8))
    nx.draw(network.graph, pos, with_labels=True, node_color='skyblue',
            node_size=1500, font_size=10, edge_color='gray')
    plt.title("Social Network")
    plt.savefig(output_path)
    plt.close()  # Close the plot to free memory
    print(f"\nSocial network graph saved to: {output_path}")

# --- Main Simulation ---
def run_simulation():
    """
    Runs the full social network simulation and friend recommendation analysis.
    """
    # Create an instance of the social network
    network = SocialNetwork()

    # Fictitious user names
    user_names = [
        "Ana", "Luis", "Marta", "Carlos", "Elena", "Pedro", "Nico", "Laura", "Sofia", "Diego",
        "Valentina", "Tomas", "Camila", "Andres", "Fernanda", "Javier", "Pablo", "Daniela", "Cristobal", "Antonia",
        "Mateo", "Isabella", "Lucas", "Mia", "Leo", "Amelia", "Daniel", "Harper", "Martin", "Evelyn",
        "Gabriel", "Abigail", "David", "Emily", "Jose", "Elizabeth", "Adrian", "Mila", "Julian", "Ella",
        "Santiago", "Avery", "Sebastian", "Zoe", "Angel", "Lily", "Alejandro", "Aria", "Juan", "Scarlett"
    ]

    genders = ["Female", "Male"]

    # Add users with attributes and display a message for each
    for name in user_names:
        age = random.randint(18, 60)
        gender = random.choice(genders)
        email = f"{name.lower()}@example.com"
        bio = f"Hello, I'm {name} and I enjoy science and music."

        network.add_user(name, age=age, gender=gender, email=email, bio=bio)
        print(f"{name} has been added to the social network.")

    # We can view a specific user's information
    user_ana = network.users["Ana"]
    print(f"\nAna's Information: {user_ana}")

    # --- Create Connections in the Network ---
    def create_random_connections(network, min_connections=10, max_connections=30):
        """
        Generates random connections between users in the social network.

        Args:
            network (SocialNetwork): The social network instance.
            min_connections (int): Minimum number of friendships to create.
            max_connections (int): Maximum number of friendships to create.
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

        # Save the adjacency matrix as a binary NumPy array
        ordered_names = list(network.users.keys())
        adj_matrix = nx.to_numpy_array(network.graph, nodelist=ordered_names, dtype=int)
        print("\nAdjacency matrix generated.")
        return adj_matrix, ordered_names

    adj_matrix, ordered_names = create_random_connections(network, min_connections=40, max_connections=100)

    # --- BFS and Code Optimization ---
    """
    We will implement a Breadth-First Search (BFS) algorithm to traverse the network.

    Theoretical Explanation of BFS:
    1. Initialization:
       - Create a queue to store nodes pending visitation.
       - Create a `visited` array to mark explored nodes.
       - Create a `level` array to store the distance of each node from the start.

    2. Start at the root node, mark it as `visited`, and add it to the queue.

    3. While the queue is not empty:
       - Dequeue the current node.
       - For each neighbor of the current node:
         - If the neighbor has not been visited:
           - Enqueue it.
           - Mark it as visited.
           - Set its level to `level[current] + 1`.

    4. The algorithm stops when the current level exceeds `max_level`.

    Time Complexity: O(V + E), where V is the number of nodes and E is the number of edges.

    The algorithm will be implemented in two ways for comparison:
    1. Using native Python loops, accelerated with Numba.
    2. Using vectorized computation with NumPy.

    We will also create a context manager to measure the execution time of code blocks.
    """

    # --- Performance Measurement ---
    @contextmanager
    def measure_time(message="Time"):
        """
        Context manager to measure and display the execution time of a code block.
        """
        start_time = time.time()
        yield
        print(f"{message}: {time.time() - start_time:.6f} s")

    # --- BFS Implementation with Loops and Numba ---
    @njit
    def recommend_friends_bfs_jit(adj_matrix, user_idx, max_level=2):
        """
        Classic BFS with loops, accelerated with Numba's JIT compiler.

        Args:
            adj_matrix (np.array): The binary adjacency matrix.
            user_idx (int): The index of the base user.
            max_level (int): Maximum depth for the BFS search.

        Returns:
            np.array: An array with recommendation counts per user index.
        """
        n = adj_matrix.shape[0]
        visited = np.zeros(n, dtype=np.bool_)
        level = -np.ones(n, dtype=np.int32)
        recommendations = np.zeros(n, dtype=np.int32)

        queue = [user_idx]
        level[user_idx] = 0
        visited[user_idx] = True

        head = 0
        while head < len(queue):
            current = queue[head]
            head += 1

            if level[current] >= max_level:
                continue

            for neighbor in range(n):
                if adj_matrix[current, neighbor]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        level[neighbor] = level[current] + 1
                        queue.append(neighbor)
                    
                    if level[current] < max_level:
                        recommendations[neighbor] += 1
        
        recommendations[user_idx] = 0  # Cannot recommend oneself
        return recommendations

    # --- Vectorized BFS Implementation with NumPy ---
    def recommend_friends_vectorized(adj_matrix, user_idx, max_level=2):
        """
        Friend recommendation using a vectorized BFS algorithm with NumPy.
        This approach uses matrix-vector products for efficient neighbor finding.

        Args:
            adj_matrix (np.ndarray): The binary adjacency matrix.
            user_idx (int): The index of the user to get recommendations for.
            max_level (int): Maximum exploration depth.

        Returns:
            np.ndarray: A vector with the recommendation count for each user.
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
            # Find neighbors of all nodes at the current level using matrix multiplication
            neighbors = adj_matrix @ current_level_nodes.astype(np.int32) > 0

            # Filter for new, unvisited nodes
            new_nodes = neighbors & (~visited)

            # Update recommendations for the new neighbors
            recommendations[new_nodes] += 1
            level[new_nodes] = current_level + 1
            visited[new_nodes] = True

            # The new neighbors become the nodes for the next level
            current_level_nodes = new_nodes

        recommendations[user_idx] = 0 # Cannot recommend oneself
        return recommendations

    # --- Display Recommendations ---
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

    # BFS with Numba (JIT)
    with measure_time("Time BFS JIT"):
        recommendations_jit = recommend_friends_bfs_jit(adj_matrix, user_idx, max_level=2)

    # BFS with NumPy (Vectorized)
    with measure_time("Time BFS Vectorized"):
        recommendations_vec = recommend_friends_vectorized(adj_matrix, user_idx, max_level=2)

    print("\n--- Recommendation Results (BFS with Numba JIT) ---")
    display_recommendations(recommendations_jit, ordered_names, user_to_recommend)

    print("\n--- Recommendation Results (BFS Vectorized) ---")
    display_recommendations(recommendations_vec, ordered_names, user_to_recommend)


if __name__ == "__main__":
    run_simulation()