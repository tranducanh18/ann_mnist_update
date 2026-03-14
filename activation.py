import numpy as np



class Liner:
    def __init__(self,input_dim, output_dim, regularization, learning_rate):
        self.w = np.random.randn(input_dim, output_dim)/10
        self.b = np.zeros((output_dim,))
        self.reg = regularization
        self.lr = learning_rate
        
    def forward(self,x):
        self.cache = (x,)
        z = x@self.w + self.b
        return z
    
    def backward(self, dloss):
        x = self.cache[0]
        dw = x.T @ dloss + self.w*self.reg
        dx  = dloss @ self.w.T
        db = np.sum(dloss, axis = 0)
        
        self.w -= self.lr * dw
        self.b -= self.lr * db
        return dx,dw,db
    
    
    
    
class Relu:
    def forward(self,x):
        self.cache = (x,)
        z = np.maximum(x,0)
        return z
        
    def backward(self,dloss):
        x = self.cache[0]
        dz = (x > 0).astype(np.float32)
        return dloss*dz
    
class LinerAndRelu:
    def __init__(self, input_dim, output_dim, regularization, learning_rate):
        self.liner = Liner(input_dim, output_dim, regularization, learning_rate)
        self.relu = Relu()
        
        
    def forward(self, hitden):
        hitden = self.liner.forward(hitden)
        return self.relu.forward(hitden)
    def backward(self,dloss):
        dhitden = self.relu.backward(dloss)
        dx,dw,db = self.liner.backward(dhitden)
        return dx,dw,db
    
    
class Softmax:
    def forward(self,score, y):
        N,C = score.shape
        
        E = np.exp(score)
        D = E / np.sum(E, axis = 1).reshape(-1,1)
        P = D[np.arange(N), y]
        self.cache = (D,)
        L = -np.log(P)
        cost = (1/N) * np.sum(L)
        return cost
    def backward(self,y):
        D = self.cache[0]
        N,C = D.shape
        dscore = D
        dscore[np.arange(N), y] -= 1
        dscore = (1/N) * dscore
        return dscore
                  
            
        
    
    
        