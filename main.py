import matplotlib.pyplot as plt
import numpy as np
from load_data import scaler, x_train, y_train, x_test, y_test, x_val, y_val
from neuron import NeuronNetwork
from train import train


net = NeuronNetwork(
    input_dim= 784,
    hitden_dims = [10],
    output_dim = 10,
    regularization = 5e-6,
    learning_rate = 1e-3,
    
)


training_cost, val_costs = train(net, x_train, y_train, x_val, y_val, batch_size = 200,epochs = 200 )
y_test_predict = net.predict(x_test)
test_acc = (y_test_predict == y_test).mean()
print(f"test_acc:{test_acc:.2f}")


#ve subplot


NeuronNetwork.save(net)

#ve do thi
fig,ax = plt.subplots()
ax.plot(training_cost, color = 'blue', label = 'train')
ax.plot(val_costs, color ="red", label= "val")
ax.set_xlabel("epochs")
ax.set_ylabel("avg cost per epoch")
ax.set_title("training_cost")
plt.legend()
plt.show()


correct_examples = x_test[y_test == y_test_predict]
correctly_classifier = scaler.inverse_transform(correct_examples[np.random.randint(correct_examples.shape[0], size = 4), :])
plt.subplot(221)
plt.imshow(correctly_classifier[0].reshape(28,28), cmap ='gray')
plt.subplot(222)
plt.imshow(correctly_classifier[1].reshape(28,28), cmap ='gray')
plt.subplot(223)
plt.imshow(correctly_classifier[2].reshape(28,28), cmap ='gray')
plt.subplot(224)
plt.imshow(correctly_classifier[3].reshape(28,28), cmap = 'gray')
plt.show()


incorrect_examples = x_test[y_test != y_test_predict]
incorrect_classifier = scaler.inverse_transform(incorrect_examples[np.random.randint(incorrect_examples.shape[0], size = 4),:])
plt.subplot(221)
plt.imshow(incorrect_classifier[0].reshape(28,28), cmap = 'gray')
plt.subplot(222)
plt.imshow(incorrect_classifier[1].reshape(28,28),cmap ='gray')
plt.subplot(223)
plt.imshow(incorrect_classifier[2].reshape(28,28), cmap='gray')
plt.subplot(224)
plt.imshow(incorrect_classifier[3].reshape(28,28),cmap='gray')
plt.show()





