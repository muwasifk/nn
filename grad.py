from enum import Enum 

class Operation(Enum):
    EMPTY = 1
    ADD = 2 
    MUL = 3 

class Scalar:
    def __init__(self, value, op=Operation.EMPTY, parents=()):
        self.value = value 
        self.grad = 0 
        self.op = op 
        self.parents = parents 
        
    def __add__(self, other):
        return Scalar(self.value + other.value, Operation.ADD, (self, other)) 

    def __mul__(self, other): 
        return Scalar(self.value * other.value, Operation.MUL, (self, other))
    
    def __repr__(self):
        return f"Scalar({self.value})"
        #return f"Scalar({self.value}) - Parents{self.parents}" 
        
    def backward(self):
        sorted_nodes = [] 
        visited = [] 
        
        def dfs(node: Scalar):
            if node in visited: return 
            visited.append(node) 
            
            for n in node.parents:
                dfs(n) 
            
            sorted_nodes.append(node) 
            
        dfs(self) 
        sorted_nodes.reverse() 

        self.grad = 1 
        for n in sorted_nodes:
            if n.op == Operation.ADD:
                p1, p2 = n.parents
                p1.grad += n.grad 
                p2.grad += n.grad
            
            elif n.op == Operation.MUL:
                p1, p2 = n.parents
                p1.grad += p2.value * n.grad 
                p2.grad += p1.value * n.grad     
    
    
    
a = Scalar(4)
b = Scalar(5) 
c = Scalar(10) 

r = a*b + c # r = 30 
r.backward()

print(r.value)
print(a.grad, b.grad, c.grad)
        
