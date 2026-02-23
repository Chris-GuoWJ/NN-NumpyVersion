import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler


def relu(x):    
    return np.maximum(0, x)

def relu_derivative(x):    
    return (x > 0).astype(float)

def linear(x):    
    return x

def linear_derivative(x):    
    return np.ones_like(x)

class NeuralNetwork:    
    def __init__(self, input_dim, hidden_dims, output_dim):
        self.layer_sizes = [input_dim] + hidden_dims + [output_dim]
        self.L = len(self.layer_sizes) - 1

        self.W = []
        self.b = []        
        for i in range(1, self.L + 1):
            n_in = self.layer_sizes[i - 1]
            n_out = self.layer_sizes[i]

            W = np.random.randn(n_out, n_in) * np.sqrt(2./n_in)
            b = np.zeros((n_out, 1))
            self.W.append(W)
            self.b.append(b)

        self.A = []
        self.Z = []

    def forward(self, X):
        self.A = [X]
        self.Z = []

        for i in range(self.L):
            W = self.W[i]
            b = self.b[i]
            Z = np.dot(W, self.A[-1]) + b
            self.Z.append(Z)

            if i == self.L - 1:
                A = linear(Z)            
            else:
                A = relu(Z)
            self.A.append(A)

        return self.A[-1]

    def backward(self, Y):
        m = Y.shape[1]
        dW = [None]*self.L
        db = [None]*self.L

        dZ = 2*(self.A[-1] - Y)/m
        dW[-1] = np.dot(dZ, self.A[-2].T)
        db[-1] = np.sum(dZ, axis=1, keepdims=True)

        for i in reversed(range(self.L - 1)):
            dA = np.dot(self.W[i+1].T, dZ)
            dZ = dA * relu_derivative(self.Z[i])
            dW[i] = np.dot(dZ, self.A[i].T)/m
            db[i] = np.sum(dZ, axis=1, keepdims=True)/m

        return dW, db

    def update(self, dW, db, lr, epoch):
        max_norm = 1        
        for i in range(self.L):
            self.grad_norm = np.linalg.norm(dW[i])            
            '''
            经过实验发现，输出层梯度居高不下
            可能是由于学习率相对输出层平坦度来说过大，故应加以限制
            于是设置该机制来促进输出层梯度下降
            '''            
            if self.grad_norm > max_norm:
                dW[i] = dW[i] * (max_norm / self.grad_norm)
            self.W[i] -= lr*dW[i]
            self.b[i] -= lr*db[i]

    def train(self, X, Y, epochs, lr, batch_size=128, verbose=True):
        m = X.shape[1]
        losses = []
        wait = 0
        D_epoch = 0#记录学习率发生变化的最近轮次数，可用来设置学习率变化机制
        best_loss = 1        

        #进入轮次循环        
        for epoch in range(epochs):            
            #再次打乱输入的训练集X与Y
            perm = np.random.permutation(m)
            X_shuffled = X[:, perm]
            Y_shuffled = Y[:, perm]        

            epoch_loss = 0            
            #进入批次循环            
            for i in range(0, m, batch_size):
                X_batch = X_shuffled[:, i:i+batch_size]
                Y_batch = Y_shuffled[:, i:i+batch_size]                            

                y_pred = self.forward(X_batch)
                loss = np.mean((y_pred - Y_batch) ** 2)
                epoch_loss += loss * X_batch.shape[1]                            

                dW, db = self.backward(Y_batch)
                self.update(dW, db, lr, epoch)                            

            if epoch % 1000 == 0:                                 
                print(f"Output layer grad norm: {self.grad_norm:.6f}")            
            #求取平均损失
            avg_loss = epoch_loss / m
            losses.append(avg_loss)                        

            #学习率持续优化机制            
            if avg_loss <= best_loss * 0.9999:
                best_loss = avg_loss            
            else:
                wait = wait + 1

            if wait == 500:
                lr = lr * 0.5
                D_epoch = epoch
                wait = 0

            '''可设置固定的学习率变化周期
            if epoch > 0 and (D_epoch == 0 or epoch - D_epoch == 2000):
                D_epoch = epoch
                lr = lr * 0.95'''                        

            if verbose and (epoch+1) % 200 == 0:                
                print(f"Epoch {epoch+1:4d}, Loss: {avg_loss:.6f}, LR: {lr:.10f}")        
        return losses
    
    def predict(self, X):            
        if X.ndim == 1:
            X = X.reshape(-1, 1)            
        return self.forward(X)
    

def generate_3d_data(n_samples=1000):
    x = np.random.uniform(0, 4, n_samples)
    y = np.random.uniform(0, 4, n_samples)
    z = np.random.uniform(0, 4, n_samples)

    target = (0.8*x + 0.3*y - 0.5*z + 0.02*x*y + 0.01*np.sin(z) + 0.1*x*z + np.random.normal(0, 0.5, n_samples))

    X = np.vstack([x, y, z])
    Y = target.reshape(1, -1)    
    return X, Y

if __name__ == '__main__':
    #X_raw, Y_raw = generate_3d_data(1000)    
    
    #注意此处在本地文件所在文件夹中创建了__init__.py文件才可调用
    from read import DataLoad

    data_loader = DataLoad()
    X_raw, Y_raw = data_loader.load()
    
    #进行数据处理
    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()    
    '''
    StandardScaler类中的fit_transform函数沿dim0进行操作，
    不仅计算训练数据的均值和方差，还会基于计算出来的均值和方差来转换训练数据
    从而把数据转换成标准的正态分布
    详见网址https://scikit-learn.org/stable/modules/preprocessing.html
    '''
    X_scaled = scaler_X.fit_transform(X_raw.T).T
    Y_scaled = scaler_Y.fit_transform(Y_raw.T).T    

    m = X_scaled.shape[1]    
    '''
    对于np.random.permutation(m)
    这个 NumPy 函数的作用是生成一个包含 0 到 m-1（0到999）的整数序列的随机排列
    例如，如果 m=5，perm 可能是一个像 [2, 0, 4, 1, 3]这样的数组
    '''
    indices = np.random.permutation(m)
    split = int(0.8 * m)    
    #划分训练集与测试集
    train_idx, test_idx = indices[:split], indices[split:]

    X_train = X_scaled[:, train_idx]
    Y_train = Y_scaled[:, train_idx]
    X_test = X_scaled[:, test_idx]
    Y_test = Y_scaled[:, test_idx]

    nn = NeuralNetwork(input_dim=3, hidden_dims=[256, 128, 64], output_dim=1)

    losses = nn.train(X_train, Y_train, epochs=20000, lr=0.01, verbose=True)

    Y_test_pred = nn.predict(X_test)    
    #反归一操作
    Y_test_true = scaler_Y.inverse_transform(Y_test.T).T
    Y_test_pred_raw = scaler_Y.inverse_transform(Y_test_pred.T).T

    from sklearn.metrics import r2_score    
    #使用R2回归系数评价模型训练成果
    r2 = r2_score(Y_test_true.flatten(), Y_test_pred_raw.flatten())    
    print(f"\nTest R^2 score: {r2:.4f}")

    #可视化部分
    plt.figure(figsize=(12,4))

    plt.subplot(1,2,1)
    plt.plot(losses)
    plt.title('Training Loss (MSE)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.yscale('log')
    plt.grid(True)

    plt.subplot(1,2,2)
    plt.scatter(Y_test_true.flatten(), Y_test_pred_raw.flatten(), alpha=0.5)
    plt.plot([Y_test_true.min(), Y_test_true.max()],            
            [Y_test_true.min(), Y_test_true.max()], 'r--', lw=2)
    plt.xlabel('True Value')
    plt.ylabel('Predicted Value')
    plt.title(f'Test Predictions (R^2 = {r2:.4f})')
    plt.grid(True)

    plt.tight_layout()

    plt.show()
