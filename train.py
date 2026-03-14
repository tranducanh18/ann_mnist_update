import numpy as np
def train(network, x_train, y_train, x_val, y_val, batch_size, epochs, report_after = 10, decay_after = 50,
          learning_rate = 1e-3, learning_rate_decay = 1.8):
    training_cost = []
    val_costs = []
    for epoch in range(epochs):
        epoch_cost = []
        random_indicies = np.random.choice(x_train.shape[0], size = x_train.shape[0], replace = True)
        x_shuffled = x_train[random_indicies]
        y_shuffled = y_train[random_indicies]
        x_batches = np.array_split(x_shuffled, batch_size)
        y_batches = np.array_split(y_shuffled, batch_size)
        
        for x_batch, y_batch in zip(x_batches, y_batches):
            cost = network.forward(x_batch, y_batch, training=True)
            epoch_cost.append(cost)
            
        avg_cost = np.mean(epoch_cost)
        training_cost.append(avg_cost)
        
        val_cost = network.forward(x_val, y_val, training=True)
        val_costs.append(val_cost)
        
        
        if (epoch + 1) % report_after == 0:
            y_train_predict = network.predict(x_train)
            train_acc = (y_train_predict == y_train).mean()
            y_val_predict = network.predict(x_val)
            val_acc = (y_val_predict == y_val).mean()
            print(f"epoch: {epoch}, avg_cost: {avg_cost}, train_acc: {train_acc}, val_acc: {val_acc}")
        
        if (epoch + 1) % decay_after == 0:
            learning_rate *= learning_rate_decay
            network.update_learning(learning_rate)
            
    return training_cost, val_costs


