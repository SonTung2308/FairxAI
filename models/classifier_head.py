import torch.nn as nn

class MultiHeadClassifier(nn.Module):
    def __init__(self, input_dim, num_race_classes=7, num_gender_classes=2, num_age_classes=9):
        super(MultiHeadClassifier, self).__init__()
        self.race_head = nn.Linear(input_dim, num_race_classes)
        self.gender_head = nn.Linear(input_dim, num_gender_classes)
        self.age_head = nn.Linear(input_dim, num_age_classes)

    def forward(self, x):
        race_out = self.race_head(x)
        gender_out = self.gender_head(x)
        age_out = self.age_head(x)
        return race_out, gender_out, age_out
