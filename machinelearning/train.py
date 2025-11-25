from torch import no_grad
from torch.utils.data import DataLoader


"""
Functions you should use.
Please avoid importing any other functions or modules.
Your code will not pass if the gradescope autograder detects any changed imports
"""
from torch import optim, tensor
from losses import regression_loss, digitclassifier_loss, languageid_loss, digitconvolution_Loss
from torch import movedim


"""
##################
### QUESTION 1 ###
##################
"""


def train_perceptron(model, dataset):
    """
    Train the perceptron until convergence.
    You can iterate through DataLoader in order to 
    retrieve all the batches you need to train on.

    Each sample in the dataloader is in the form {'x': features, 'label': label} where label
    is the item we need to predict based off of its features.
    """
    with no_grad():
        dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
        "*** YOUR CODE HERE ***"
        converged = False

        while not converged:
            converged = True
            for i in range(len(dataset)):
                sample = dataset[i]
                x = sample['x']
                y = sample['label']

                x = x.view(-1)
                y_real = int(y.item())

                value = model(x)
                y_pred = 1 if value.item() >= 0 else -1

                if y_pred != y_real:
                    converged = False
                    model.w += (y_real * x).view(1, -1)


def train_regression(model, dataset):
    """
    Trains the model.

    In order to create batches, create a DataLoader object and pass in `dataset` as well as your required 
    batch size. You can look at PerceptronModel as a guideline for how you should implement the DataLoader

    Each sample in the dataloader object will be in the form {'x': features, 'label': label} where label
    is the item we need to predict based off of its features.

    Inputs:
        model: Pytorch model to use
        dataset: a PyTorch dataset object containing data to be trained on
        
    """
    "*** YOUR CODE HERE ***"
    batch_size = 64
    lr = 0.001
    max_epochs = 5000
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = optim.SGD(model.parameters(), lr=lr)

    for epoch in range(max_epochs):
        total_loss = 0
        num_batches = 0

        for batch in dataloader:
            x = batch['x']
            y = batch['label']

            optimizer.zero_grad()

            y_pred = model(x)

            loss = regression_loss(y_pred, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1
        average_loss = total_loss / num_batches
        if average_loss < 0.01:
            break


def train_digitclassifier(model, dataset):
    """
    Trains the model.
    """
    model.train()
    """ YOUR CODE HERE """
    batch_size = 64
    lr = 0.001
    max_epochs = 20

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(max_epochs):
        for batch in dataloader:
            x = batch['x']
            y = batch['label']

            optimizer.zero_grad()

            y_mod = model(x)

            loss = digitclassifier_loss(y_mod, y)
            loss.backward()
            optimizer.step()
        
        val = dataset.get_validation_accuracy()

        if val >= 0.98:
            break


def train_languageid(model, dataset):
    """
    Trains the model.

    Note that when you iterate through dataloader, each batch will returned as its own vector in the form
    (batch_size x length of word x self.num_chars). However, in order to run multiple samples at the same time,
    get_loss() and run() expect each batch to be in the form (length of word x batch_size x self.num_chars), meaning
    that you need to switch the first two dimensions of every batch. This can be done with the movedim() function 
    as follows:

    movedim(input_vector, initial_dimension_position, final_dimension_position)

    For more information, look at the pytorch documentation of torch.movedim()
    """
    model.train()
    "*** YOUR CODE HERE ***"
    batch_size = 32
    lr = 0.0015
    max_epochs = 40

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(max_epochs):
        for batch in dataloader:
            x = batch['x']
            y = batch['label']

            x = movedim(x, 1, 0)

            z = [x[i] for i in range(x.shape[0])]

            optimizer.zero_grad()

            y_pred = model(z)

            loss = languageid_loss(y_pred, y)
            loss.backward()
            optimizer.step()
        
        val = dataset.get_validation_accuracy()

        if val >= 0.90:
            break



def Train_DigitConvolution(model, dataset):
    """
    Trains the model.
    """
    """ YOUR CODE HERE """
    model.train()

    batch_size = 64
    lr = 0.001
    max_epochs = 10

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(max_epochs):
        for batch in dataloader:
            x = batch['x']
            y = batch['label']

            optimizer.zero_grad()

            y_pred = model(x)

            loss = digitconvolution_Loss(y_pred, y)
            loss.backward()
            optimizer.step()
        
