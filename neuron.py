import numpy as np
from activation import Liner,Relu, LinerAndRelu, Softmax
import pickle

class NeuronNetwork:
    def __init__(self,input_dim, hitden_dims, output_dim, regularization,learning_rate):
        dismention = [input_dim] + hitden_dims
        self.layers = []
        for i in range(1,len(dismention)):
            self.layers.append(LinerAndRelu(dismention[i-1], dismention[i], regularization, learning_rate))
        self.final_layer = Liner(output_dim, dismention[-1], regularization, learning_rate)        
        self.softmax = Softmax()
        
    def update_learning(self,learning_rate):
        for layer in self.layers:
            layer.liner.lr = learning_rate
        self.final_layer.lr = learning_rate
    def predict(self,x):
        hitden = x
        for layer in self.layers:
            hitden = layer.forward(hitden)
        score = self.final_layer.forward(hitden)
        
        return np.argmax(score, axis = 1)
        
        
        
    def forward(self,x,y,training = True):
        hitden = x
        for layer in self.layers:
            hitden = layer.forward(hitden)
        score = self.final_layer.forward(hitden)
        cost = self.softmax.forward(score,y)
        if not training:
            return cost
        #dloss
        dloss = self.softmax.backward(y)
        dloss,_,_ = self.final_layer.backward(dloss)
        
        
        for i in range(len(self.layers)-1, -1,-1):
            dloss,_,_ = self.layers[i].backward(dloss)
            
            
            
        return cost
    
    
    
    @staticmethod
    def save(model):
        """
        Save the neural network into a pickle file
        """
        with open("model/model.pickle", "wb") as f:
            pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load():
        """
        Load the model from a pickle file
        """
        with open("model/model.pickle", "rb") as f:
            model = pickle.load(f)
        return model
    
    