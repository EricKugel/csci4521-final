import matplotlib.pyplot as plt
import torch
import tqdm

assert torch.cuda.is_available()

def show_image_from_tensor(tensor: torch.Tensor):
    plt.figure(figsize=(2, 2))
    # Move the (one) color channels to the last dimension
    # Honestly not sure why the colors get reversed, reverse cmap fixes it
    plt.imshow(tensor.permute(1, 2, 0), cmap="Greys_r")
    plt.savefig("output.png")

# Everything below adapted from class 5.3 notebook

# Assumes network is on the GPU
def train(network,  data_generator, loss_function, optimizer, model_name):
  network.train() # updates any network layers that behave differently in training and execution
  avg_loss = 0
  num_batches = 0
  for features, labels in tqdm.tqdm(data_generator):
    # GPU acceleration!
    features, labels = features.to("cuda"), labels.to("cuda")
    optimizer.zero_grad()                            # Gradients need to be reset each batch
    prediction = network(features)                 # Forward pass: compute the output class given a image
    loss = loss_function(prediction, labels)  # Compute the loss: difference between the output and correct result
    loss.backward()                                  # Backward pass: compute the gradients of the model with respect to the loss
    optimizer.step()
    avg_loss += loss.item()
    num_batches += 1
  return avg_loss/num_batches

# Assumes network is on the gpu
def test(network, test_loader, loss_function):
  network.eval() # Updates any network layers that behave differently in training and execution
  test_loss = 0
  num_batches = 0
  with torch.no_grad():
    for data, target in test_loader:
      data, target = data.to("cuda"), target.to("cuda")
      output = network(data)
      test_loss += loss_function(output, target).item()
    #   pred = output.data.max(1, keepdim=True)[1] # TODO: How to get the accuracy for multi-target?
      num_batches += 1
  test_loss /= num_batches
  return test_loss

def logResults(epoch, num_epochs, train_loss, train_loss_history, test_loss, test_loss_history, epoch_counter, print_interval=1000):
  if (epoch%print_interval == 0):  print('Epoch [%d/%d], Train Loss: %.4f, Test Loss: %.4f' %(epoch+1, num_epochs, train_loss, test_loss))
  train_loss_history.append(train_loss)
  test_loss_history.append(test_loss)
  epoch_counter.append(epoch)

def graphLoss(epoch_counter, train_loss_hist, test_loss_hist, loss_name="Loss", start = 0):
  fig = plt.figure()
  plt.plot(epoch_counter[start:], train_loss_hist[start:], color='blue')
  plt.plot(epoch_counter[start:], test_loss_hist[start:], color='red')
  plt.legend(['Train Loss', 'Test Loss'], loc='upper right')
  plt.xlabel('#Epochs')
  plt.ylabel(loss_name)
  plt.savefig("loss_curve.png")

def trainAndGraph(network, training_generator, testing_generator, loss_function, optimizer, num_epochs, learning_rate, network_name, logging_interval=1):
  #Arrays to store training history
  test_loss_history = []
  epoch_counter = []
  train_loss_history = []
  network.to("cuda")
  best_loss = float("inf")
  for epoch in range(num_epochs):
    avg_loss = train(network, training_generator, loss_function, optimizer, network_name)
    test_loss = test(network, testing_generator, loss_function)
    if test_loss < best_loss:
        best_loss = test_loss
        torch.save(network.state_dict(), f"saved_models/{network_name}.pt")
    logResults(epoch, num_epochs, avg_loss, train_loss_history, test_loss, test_loss_history, epoch_counter, logging_interval)

  graphLoss(epoch_counter, train_loss_history, test_loss_history)

def computeLabelAccuracy(networkModel, data_loader, label_text=""):
  correct = 0
  total = 0
  with torch.no_grad():
    for data, target in tqdm.tqdm(data_loader):
      data, target = data.to("cuda"), target.to("cuda")
      output = networkModel(data)
      pred = output.data > 0
      actual = target.data.view_as(pred)
      correct += pred.eq(actual).all(dim = 1).sum()
      total += pred.shape[0]

  print('\n{}: Accuracy: {}/{} ({:.1f}%)'.format(
    label_text, correct, total,
    100. * correct / total))

# Per class accuracy is a terrible metric... correlates exactly inversely with the amount
# of representation each class has in the dataset
def computePerClassAccuracy(network_model, data_loader, classes, label_text=""):
    correct = torch.zeros(len(classes)).to("cuda")
    n = torch.zeros(len(classes)).to("cuda")
    total = 0
    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to("cuda"), target.to("cuda")
            output = network_model(data)
            pred = output.data > 0
            correct += pred.eq(target).sum(dim = 0)
            total += pred.shape[0]
            n += target.sum(dim = 0)
        print(f"{label_text} (n={total}) accuracy per class:")
        class_info = sorted(list(map(tuple, zip(n, correct, classes))), reverse=True)
        for class_n, class_correct, specific_class in class_info:
            print(f"{specific_class.ljust(20, " ")}: {100.0 * class_correct / total:.1f}% (n={int(class_n)})")