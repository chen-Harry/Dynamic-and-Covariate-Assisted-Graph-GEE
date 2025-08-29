from src.GEE import graph_encoder_embed
import numpy as np
from numpy import linalg as LA

class TemporalGraph:
    def __init__(self, n, X, Y, k=None, **kwargs):
        self.n = n
        self.X = X
        self.Y = Y

        # Detect whether labels are given as probabilities
        # not actually implemented
        self.possibility_detected = False
        
        if Y.shape[1] > 1:
            self.k = Y.shape[1]
            self.possibility_detected = True
        elif k is not None:
            self.k = k
            self.possibility_detected = False
        else:
            self.possibility_detected = False
            self.k = Y[:,0].max() + 1

        self.Z, self.W, self.nk = graph_encoder_embed(X, Y, n, Correlation=False, k=self.k, **kwargs)  # Initial embedding
        self.history = {}
        self.save_state(0)  # Save initial state

    def save_state(self, t):
        state = {}
        state["Z"] = self.Z.copy()
        state["Y"] = self.Y.copy()
        state["embedding"] = self.get_normalised_embedding()
        self.history[self.t] = state

    def update_W(self):
        """
        Update the weight matrix W based on self.nk
        """
        if self.possibility_detected:
            self.W = self.Y / self.nk

        else:
            self.W = np.zeros((self.n, self.k))
            for i in range(self.n):
                self.W[i, self.Y[i][0]] = 1 / self.nk[0, self.Y[i][0]]

    def get_normalised_embedding(self):
        """
        Returns the normalised embedding matrix Z.
        Normalisation is done by dividing each row by its L2 norm.

        Code is copied from the original GEE implementation.
        """
        row_norm = LA.norm(self.Z, axis = 1)
        reshape_row_norm = np.reshape(row_norm, (self.n,1))

        with np.errstate(invalid='ignore'):
            normalised_embedding =  np.nan_to_num(self.Z/reshape_row_norm)
        
        return normalised_embedding

    def add_edge(self, edge):
        """
        Edge of the form [v_i, v_j, edg_i_j]
        where v_i and v_j are vertex indices and edg_i_j is the weight of the edge between them.
        Updates the embedding matrix Z based on the new edge.
        """
        
        v_i, v_j, edg_i_j = int(edge[0]), int(edge[1]), edge[2]

        label_i = self.Y[v_i][0]
        label_j = self.Y[v_j][0]

        if label_j >= 0:
            self.Z[v_i, label_j] += (1/self.nk[0, label_j]) * edg_i_j
        if label_i >= 0 and v_i != v_j:
            # avoid double counting self-loops
            self.Z[v_j, label_i] += (1/self.nk[0, label_i]) * edg_i_j

    def delete_edge(self, edge):
        """
        Edge of the form [v_i, v_j, edg_i_j]
        Removes the edge from the graph and updates the embedding matrix Z.
        """
        self.X = self.X[~np.all(self.X == edge, axis=1)] # remove edge from edge list X
        v_i, v_j, edg_i_j = int(edge[0]), int(edge[1]), edge[2]

        self.add_edge([v_i, v_j, -edg_i_j])

    def add_edges(self, edges):
        """
        Adds multiple edges to the graph.
        Each edge is of the form [v_i, v_j, edg_i_j].
        """
        for edge in edges:
            self.add_edge(edge)

    def node_change_label(self, node, old_label, new_label):
        """
        Change the label of a node and update the embedding matrix Z accordingly.
        Method is overwritten in subclasses.
        """
        # update internal label list Y
        self.Y[node][0] = new_label

        # TODO make this work for possibility version
        if self.possibility_detected:
            assert old_label.shape == (self.k,) and new_label.shape == (self.k,), "Labels must be vector of probabilities."
            new_nk = self.nk + new_label - old_label
        else:
            new_nk = self.nk.copy()
            new_nk[0, old_label] -= 1
            new_nk[0, new_label] += 1

        self.Z = self.Z * self.nk

        if self.possibility_detected:
            for edge in self.X:
                v_i, v_j, edg_i_j = int(edge[0]), int(edge[1]), edge[2]
                if v_i == node:
                    for k in range(self.k):
                        #TODO
                        pass
          
        else:
            for edge in self.X:
                v_i, v_j, edg_i_j = int(edge[0]), int(edge[1]), edge[2]
                if v_i == node:
                    self.Z[v_j, old_label] -= edg_i_j
                    self.Z[v_j, new_label] += edg_i_j

                elif v_j == node:
                    self.Z[v_i, old_label] -= edg_i_j 
                    self.Z[v_i, new_label] += edg_i_j 

        self.Z = self.Z / new_nk
        self.nk = new_nk

    def set_new_Y(self, new_Y):
        """
        Set a new label matrix Y and update the embedding matrix Z accordingly.
        """
        for i in range(self.n):
            old_label = self.Y[i][0]
            new_label = new_Y[i][0]
            if old_label != new_label:
                self.node_change_label(i, old_label, new_label)


class TemporalGraphExpDecay(TemporalGraph):
    """
    TemporalGraph with exponential decay of edges.
    This is the version actually used in all of the implementations.
    """

    def __init__(self, n, X, Y, k=None, alpha=1, **kwargs):
        self.alpha = alpha
        self.t = 0        
        
        super().__init__(n, X, Y, k=k, **kwargs)

    def increment_time(self):
        """
        Increment the time step and apply exponential decay to the edges.
        """
        self.t += 1

        # Apply decay to the embedding matrix Z
        self.Z *= self.alpha

    def node_change_label(self, node, old_label, new_label):
        """
        Change the label of a node and update self.nk
        """

        # update internal label list Y
        self.Y[node][0] = new_label

        # TODO make this work for possibility version
        if self.possibility_detected:
            assert old_label.shape == (self.k,) and new_label.shape == (self.k,), "Labels must be vector of probabilities."
            new_nk = self.nk + new_label - old_label
        else:
            new_nk = self.nk.copy()
            new_nk[0, old_label] -= 1
            new_nk[0, new_label] += 1

        self.nk = new_nk

    def add_edges(self, edges, t_increment=True):
        """
        Adds multiple edges to the graph and applies exponential decay if t_increment is True.
        Each edge is of the form [v_i, v_j, edg_i_j].
        """
        if t_increment:
            self.increment_time()
        
        super().add_edges(edges)

    
class Covariate_Assisted_TemporalGraph(TemporalGraph):
    """
    TemporalGraph with covariates.
    """

    def __init__(self, n, X, Y, k=None, alpha=1, beta=1, **kwargs):
        self.alpha = alpha # decay factor for edges
        self.beta = beta   # covariates
        self.t = 0
        super().__init__(n, X, Y, k=k, **kwargs)

    def increment_time(self):
        """
        Increment the time step and apply exponential decay to the edges.
        """
        self.t += 1

        # Apply decay to the embedding matrix Z
        self.Z *= self.alpha

    def add_edges(self, edges, t_increment=True):
        if t_increment:
            self.increment_time()
        
        super().add_edges(edges)

    def node_change_label(self, node, old_label, new_label):
        """
        Change the label of a node and update self.nk
        """

        # update internal label list Y
        self.Y[node][0] = new_label

        # TODO make this work for possibility version
        if self.possibility_detected:
            assert old_label.shape == (self.k,) and new_label.shape == (self.k,), "Labels must be vector of probabilities."
            new_nk = self.nk + new_label - old_label
        else:
            new_nk = self.nk.copy()
            new_nk[0, old_label] -= 1
            new_nk[0, new_label] += 1

        self.nk = new_nk

    def get_Z_cov(self, covariates):
        """
        Returns XX^T W where X is the covariate matrix and W is the weight matrix.
        """
        if covariates.shape[0] != self.n:
            raise ValueError("Covariates must have the same number of rows as the number of nodes in the graph.")

        self.update_W()
        return np.matmul(covariates, np.matmul(covariates.T, self.W))
    
    def beta_initial_guess(self, covariates):
        """
        Returns an initial guess for beta based on the ratio of the norms of Z and the Z_cov
        """
        return ((self.Z**2).sum(axis=1).mean() / (self.get_covariate_embedding(covariates)**2).sum(axis=1).mean())**(1/2)

    def get_covariate_embedding(self, covariates):
        """
        Returns the covariate embedding matrix.
        Assumes covariates is a matrix of shape (n, m) where n is the number of nodes and m is the number of covariates.
        """

        return self.Z + self.beta * self.get_Z_cov(covariates)

    def get_normalised_embedding(self, covariates=None):
        """
        If covariates is not None, returns normalised Covariate-Assisted GEE embedding
        """

        if covariates is None:
            return super().get_normalised_embedding()
        
        Z_embedding = self.get_covariate_embedding(covariates)
        row_norm = LA.norm(Z_embedding, axis = 1)
        reshape_row_norm = np.reshape(row_norm, (self.n,1))

        with np.errstate(invalid='ignore'):
            normalised_embedding =  np.nan_to_num(Z_embedding/reshape_row_norm)
        
        return normalised_embedding


        
