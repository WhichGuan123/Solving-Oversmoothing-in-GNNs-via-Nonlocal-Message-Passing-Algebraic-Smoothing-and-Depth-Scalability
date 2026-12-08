import torch


def train(net, optimizer, criterion, data):
    net.train()
    optimizer.zero_grad()
    output, _ = net(data.x, data.adj, track_energy=False)
    loss = criterion(output[data.train_mask], data.y[data.train_mask])
    acc = accuracy(output[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss, acc 

@torch.no_grad()
def val(net, criterion, data):
    net.eval()
    output, _ = net(data.x, data.adj, track_energy=False)
    loss_val = criterion(output[data.val_mask], data.y[data.val_mask])
    acc_val = accuracy(output[data.val_mask], data.y[data.val_mask])
    return loss_val, acc_val

@torch.no_grad()
def test(net, criterion, data):
    net.eval()
    output, _ = net(data.x, data.adj, track_energy=False)
    loss_test = criterion(output[data.test_mask], data.y[data.test_mask])
    acc_test = accuracy(output[data.test_mask], data.y[data.test_mask])
    return loss_test, acc_test

def accuracy(output, labels):
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    return correct / len(labels)

@torch.no_grad()
def evalenergy(net,data):
    net.eval()
    _, energylist = net(data.x, data.adj, data.degree)
    return energylist