import torch
import torch.nn as nn
import torch.nn.functional as F

class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()

        self.hidden_size = hidden_size
        self.U = nn.Linear(input_size, hidden_size)
        self.V = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W = nn.Linear(hidden_size, output_size)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, input, previous_hidden):
        h_t = F.tanh(self.V(previous_hidden) + self.U(input))
        output = self.W(h_t)
        output = self.softmax(output)

    def init_hidden(self):
        return torch.zeros(1, self.hidden_size)
    
    def evaluate(self, name_tensor):
        hidden = self.init_hidden()

        for i in range(name_tensor.size()[1]):
            output, hidden = self(name_tensor[0][i], hidden)
        
        return output
    

rnn = RNN(n_letters, n_hidden, n_categories)
loss_fn = nn.NLLLoss()
learning_rate = 0.005
optimizer = torch.optim.SGD(rnn.parameters(), lr=learning_rate)

def train_rnn(language_tensor, name_tensor):
    optimizer.zero_grad()
    hidden = rnn.init_hidden()
    for i in range(name_tensor.size()[1]):
        output, hiddem = rnn(name_tensor[0][i], hidden)
    
    loss = loss_fn(output, language_tensor)
    loss.backward()

    optimizer.step()

    return output, loss.item()




class GRU(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.i2h_u = nn.Linear(input_size, hidden_size)
        self.h2h_u = nn.Linear(hidden_size, hidden_size)
        
        self.i2h_r = nn.Linear(input_size, hidden_size)
        self.h2h_r = nn.Linear(hidden_size, hidden_size)

        self.i2h_h = nn.Linear(input_size, hidden_size)
        self.h2h_h = nn.Linear(hidden_size, hidden_size)

        self.h2o = nn.Linear(hidden_size, output_size)
        self.softmax = nn.LogSoftmax(dim=1)
    
    def forward(self, input, hidden):
        u_t = torch.sigmoid(self.i2h_u(input) + self.h2h_u(hidden))

        r_t = torch.sigmoid(self.i2h_r(input) + self.h2h_r(hidden))

        h_tilde = torch.tanh(self.i2h_h(input) + self.h2h_h(r_t * hidden))

        hidden = (1 - u_t) * hidden + u_t * h_tilde

        output = self.h2o(hidden)
        output = self.softmax(output)

        return output, hidden
    


class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.i2h_f = nn.Linear(input_size, hidden_size)
        self.h2h_f = nn.Linear(hidden_size, hidden_size)

        self.i2h_i = nn.Linear(input_size, hidden_size)
        self.h2h_i = nn.Linear(hidden_size, hidden_size)

        self.i2h_o = nn.Linear(input_size, hidden_size)
        self.h2h_o = nn.Linear(hidden_size, hidden_size)

        self.h2o = nn.Linear(hidden_size, output_size)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, input, hidden):
        f_t = torch.sigmoid(self.i2h_f(input)) * self.h2h_f(hidden)

        i_t = torch.sigmoid(self.i2h_i(input)) * torch.tanh(input)

        o_t = torch.sigmoid(self.i2h_o(input)) 
        
        hidden = o_t * torch.tanh(f_t + i_t)

        output = self.softmax(hidden)

        return hidden, output, f_t+i_t



class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # f weights
        self.i2h_f = nn.Linear(input_size, hidden_size)
        self.h2h_f = nn.Linear(hidden_size, hidden_size)

        # i weights
        self.i2h_i = nn.Linear(input_size, hidden_size)
        self.h2h_i = nn.Linear(hidden_size, hidden_size)

        # c weights
        self.i2h_c = nn.Linear(input_size, hidden_size)
        self.h2h_c = nn.Linear(hidden_size, hidden_size)

        # o weights
        self.i2h_o = nn.Linear(input_size, hidden_size)
        self.h2h_o = nn.Linear(hidden_size, hidden_size)

        self.h2o = nn.Linear(hidden_size, output_size)
        self.softmax = nn.LogSoftmax(dim=1)

        # weight initialization: recurrent weights = orthogonal, input weights = xavier, all gates bias set to 0, except for forget gate which bias is set to 1.
        for layer in [self.h2h_f, self.h2h_i, self.h2h_c, self.h2h_o]:
            nn.init.orthogonal_(layer.weight)   # orthogonal matrix -> eigenvalue = 1 -> avoid weight exploding or vanishing
            nn.init.constant_(layer.bias, 0.0)

        for layer in [self.i2h_f, self.i2h_i, self.i2h_c, self.i2h_o]:
            nn.init.xavier_uniform_(layer.weight)   # linear model: standard xavier weight init
            nn.init.constant_(layer.bias, 0.0)

        # f bias initialized to 1 --> Setting forget gate bias to +1 helps the model preserve old memory early in training.
        self.i2h_f.bias.data.fill_(1.0)
                
        # h2o weight init
        nn.init.xavier_uniform_(self.h2o.weight)
        nn.init.constant_(self.h2o.bias, 0.0)

    def forward(self, input, hidden, cell):
        f = torch.sigmoid(self.i2h_f(input) + self.h2h_f(hidden))  # forget gate
        i = torch.sigmoid(self.i2h_i(input) + self.h2h_i(hidden))  # input gate
        c = torch.tanh(self.i2h_c(input) + self.h2h_c(hidden))     # new cell gate
        o = torch.sigmoid(self.i2h_o(input) + self.h2h_o(hidden))  # output gate

        cell = f * cell + i * c
        hidden = o * torch.tanh(cell)
        output = self.softmax(self.h2o(hidden))

        return hidden, cell, output
    
