# Fully Connected Feedforward Neural Network
## Input size: (3, n_samples)
## Output size: (1, n_samples)

___
## Training process:
### Function: target = 0.8*x + 0.3*y - 0.5*z + 0.02*x*y + 0.01*sin(z) + 0.1*x*z + random noise

___

### Train 1
**Condition:**
&emsp;&emsp;hidden-layer num: 2  
&emsp;&emsp;hidden-layer size:256, 128  
&emsp;&emsp;learning rate: 0.01(origin), mutiply by 0.95 while epoch num reach an integer multiple of 10000
&emsp;&emsp;batch size: 128
&emsp;&emsp;epochs: 20000
&emsp;&emsp;n_samples = 1000

1.1: 
Epoch: 200 -> Loss: 0.127315
Epoch: 20000 -> Loss: 0.099419
![Train 1.1](Train1.1.png "Train effect")

1.2:
![Train 1.2](Train1.2.png "Train effect")

___

### Train 2
**Condition:**
&emsp;&emsp;hidden-layer num: 2  
&emsp;&emsp;hidden-layer size:256, 128  
&emsp;&emsp;learning rate: 0.01(origin), mutiply by 0.5 when reaching 5000 times without optimization
&emsp;&emsp;batch size: 128
&emsp;&emsp;epochs: 20000
&emsp;&emsp;n_samples = 1000

2.1：
Epoch：200 -> Loss: 0.116620, lr: 0.01
Epoch: 20000 -> Loss: 0.083358 lr: 0.00125
![Train 2.1](Train2.1.png "Train effect")

___

### Train 3
**Condition:**
&emsp;&emsp;hidden-layer num: 3  
&emsp;&emsp;hidden-layer size:256, 128 ,64 
&emsp;&emsp;learning rate: 0.01(origin), mutiply by 0.5 when reaching 500 times without optimization
&emsp;&emsp;batch size: 128
&emsp;&emsp;epochs: 20000
&emsp;&emsp;n_samples = 1000

3.1.1:
Epoch  200, Loss: 0.115924, LR: 0.0100000000
Epoch 1000, Loss: 0.107927, LR: 0.0050000000
Epoch 2000, Loss: 0.106041, LR: 0.0012500000
Epoch 3000, Loss: 0.105632, LR: 0.0003125000
Epoch 4000, Loss: 0.105522, LR: 0.0000781250
Epoch 5000, Loss: 0.105500, LR: 0.0000195313
Epoch 6000, Loss: 0.105492, LR: 0.0000048828
Epoch 7000, Loss: 0.105491, LR: 0.0000012207
Epoch 9000, Loss: 0.105491, LR: 0.0000000763
Epoch 10000, Loss: 0.105490, LR: 0.0000000191
Epoch 20000, Loss: 0.105490, LR: 0.0000000000
![Train 3.1.1](Train3.1.1.png "T E")

3.1.2：
Epoch  200, Loss: 0.123484, LR: 0.0100000000
Epoch 1000, Loss: 0.115881, LR: 0.0050000000
Epoch 2000, Loss: 0.113978, LR: 0.0012500000
Epoch 3000, Loss: 0.113535, LR: 0.0003125000
Epoch 4000, Loss: 0.113437, LR: 0.0000781250
Epoch 5000, Loss: 0.113408, LR: 0.0000195313
Epoch 6000, Loss: 0.113400, LR: 0.0000048828
Epoch 7000, Loss: 0.113399, LR: 0.0000012207
Epoch 8000, Loss: 0.113398, LR: 0.0000003052
Epoch 9000, Loss: 0.113398, LR: 0.0000000763
Epoch 20000, Loss: 0.113398, LR: 0.0000000000
![Train 3.1.2](Train3.1.2.png "T E")

3.1.3：
![Train 3.1.3](Train3.1.3.png "T E")

3.1.4：
![Train 3.1.4](Train3.1.4.png "T E")

3.1.5：
![Train 3.1.5](Train3.1.5.png "T E")

**Condition:**
&emsp;&emsp;hidden-layer num: 3  
&emsp;&emsp;hidden-layer size:256, 128 ,64 
&emsp;&emsp;learning rate: 0.01(origin), mutiply by 0.4 when reaching 500 times without optimization
&emsp;&emsp;batch size: 128
&emsp;&emsp;epochs: 20000
&emsp;&emsp;n_samples = 1000

3.2.1：
![Train 3.2.1](Train3.2.1.png "T E")

3.2.2：
![Train 3.2.2](Train3.2.2.png "T E")

3.2.3：
![Train 3.2.3](Train3.2.3.png "T E")
