import numpy as np
import torch
import torch.nn as nn
from einops import rearrange
import torch.optim as optim
import torch.nn.functional as F
import torch.nn.init as init
import math
import time
# import logging

# 配置日志
# logging.basicConfig(
#     level=logging.DEBUG,
#     format='%(asctime)s - %(name)s - %(levelname)s %(threadName)s - %(process)d - %(message)s ',
#     filename='0.2log.log'
# )
# logger = logging.getLogger("hyperparameters ablation 0.2")
# logger.info("程序启动")

torch.manual_seed(66)

def msg_package(epoch,start,end,epoch_avg_loss):
    pre_log_msg="epoch:"
    pre_log_msg+=str(epoch)
    pre_log_msg+=" loss: "
    pre_log_msg+=str(epoch_avg_loss.detach().numpy())
    pre_log_msg+=" time:"
    pre_time=str(end-start)
    pre_log_msg+=pre_time
    pre_log_msg+="s"
    return pre_log_msg


class Complex_Linear(nn.Linear):
    def __init__(self,in_features,out_features):
        super(Complex_Linear,self).__init__(in_features,out_features)
    
    def forward(self,x):
        x = torch.view_as_real(x).transpose(-2,-1)
        x = torch.nn.functional.linear(x,self.weight).transpose(-2,-1)
        if x.dtype!=torch.float32:
            x = x.to(torch.float32)
        x = torch.view_as_complex(x.contiguous())
        return x

class CirculantAttention(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.qkv = Complex_Linear(dim,dim*3)
        self.gate = nn.Sequential(nn.Linear(dim,dim),nn.SiLU())
        self.proj = nn.Linear(dim,dim)
    
    def forward(self,x):
        b,c,h,w = x.shape
        n = h*w 
        #1.维度转换
        x_seq=x.reshape(b,c,n).permute(0,2,1)
        #2.门控生成
        gate = self.gate(x_seq)
        #3.时域->频域转换
        x_spatial = x_seq.reshape(b,h,w,c)
        x_fft = torch.fft.rfft2(x_spatial,dim=(1,2),norm='ortho')#(复数)归一化因子为1/sqrt(n)（使实数FFT正交化）
        #4.qkv生成复数线性投影
        qkv = self.qkv(x_fft)
        q,k,v = torch.chunk(qkv,chunks=3,dim=-1)
        #5.频域注意力计算 共轭QxK->逆RFFT->时域
        attn_fft = torch.conj(q)*k #频域元素乘法;torch.conj执行的是惰性共轭，这意味着共轭操作是延迟执行的，直到你需要实际的共轭张量时才会进行计算。
        attn_spatial = torch.fft.irfft2(attn_fft,s=(h,w),dim=(1,2),norm='ortho')
        attn_weight = attn_spatial.reshape(b,n,c).softmax(dim=1).reshape(b,h,w,c)#注意力权重归一化
        #6.价值加权，注意力权重->频域->共轭xV->逆RFFT->时域
        attn_fft = torch.fft.rfft2(attn_weight,dim=(1,2))#权重->频域
        v_weighted_fft=torch.conj(attn_fft)*v 
        v_weighted_spatial = torch.fft.irfft2(v_weighted_fft,s=(h,w),dim=(1,2),norm='ortho')#频域->时域
        #7.门控调制->输出投影->维度还原
        out_seq = v_weighted_spatial.reshape(b,n,c)*gate #门控加权
        out_seq = self.proj(out_seq)#线性投影
        out = out_seq.reshape(b,c,h,w)#还原为输入格式
        return out

class My_SSM(nn.Module):
    def __init__(self):
        super(My_SSM, self).__init__()
        self.embed=nn.Embedding(4864,768)
        self.A = nn.Linear(48,48)
        self.B = nn.Parameter(torch.randn(16,48))
        self.C = nn.Linear(16,1)
        self.D = nn.Linear(48,1)
    def forward(self, input):
        x= self.embed(input)
        x_trans=rearrange(x, 'B L (n d) -> B n L d',n=16)
        B_trans=self.B.unsqueeze(0)
        B_trans=B_trans.unsqueeze(2)
        x_A=self.A(x_trans)
        B_dot=B_trans*x_trans
        h_t=x_A+B_dot
        h_t_transC=rearrange(h_t,'B n L d -> B L d n')
        h_t_transC_res=self.C(h_t_transC)
        h_t=rearrange(h_t_transC_res,'B L d n->B n L d')
        h_t_D=self.D(h_t).squeeze(3)
        res=torch.matmul(h_t_D,x)
        return res

class DFT_Denoising_Decoder(nn.Module):
    def __init__(self, alpha=0.2):
        super(DFT_Denoising_Decoder, self).__init__()
        self.DFT = CirculantAttention(12)
        self.W_Q = nn.Linear(768,768)
        self.W_K = nn.Linear(768,768)
        self.W_V = nn.Linear(768,768)
        self.W_o = nn.Linear(768,4864)
        self.alpha = alpha

    def forward(self, encoder_outputs, encoder_hidden):
        encoder_outputs= rearrange(encoder_outputs,'B L (n d)->B n L d',n=12)
        encoder_outputs= rearrange(encoder_outputs,'B n L d->B n (L d)')
        encoder_outputs= rearrange(encoder_outputs,'B L (n d)->B L n d',n=8)
        encoder_outputs=self.DFT(encoder_outputs)
        encoder_outputs=rearrange(encoder_outputs,'B L n d->B L (n d)')
        encoder_outputs = rearrange(encoder_outputs,'B L (n d)->B L n d',n=1)
        encoder_outputs = rearrange(encoder_outputs,'B L n d-> B n (L d)')

        encoder_hidden= rearrange(encoder_hidden,'B L (n d)->B n L d',n=12)
        encoder_hidden= rearrange(encoder_hidden,'B n L d->B n (L d)')
        encoder_hidden= rearrange(encoder_hidden,'B L (n d)->B L n d',n=8)
        encoder_hidden=self.DFT(encoder_hidden)
        encoder_hidden=rearrange(encoder_hidden,'B L n d->B L (n d)')
        encoder_hidden = rearrange(encoder_hidden,'B L (n d)->B L n d',n=1)
        encoder_hidden = rearrange(encoder_hidden,'B L n d-> B n (L d)')

        Q_rep = self.W_Q(encoder_outputs)
        K_rep = self.W_K(encoder_hidden)
        V_rep = self.W_V(encoder_outputs)
        Q_soft = F.softmax(Q_rep,dim=-1)
        K_soft = F.softmax(K_rep,dim=-1)
        Q_K_diff = Q_soft-self.alpha*K_soft
        res = Q_K_diff*V_rep
        # final_res = self.temp(self.layerNom(self.W_o(res)))
        final_res = self.W_o(res)

        return final_res.squeeze(1),res






if __name__=='__main__':
    # a=torch.randn((1,200,768))
    # print(a.shape)
    model=My_SSM()
    model1=DFT_Denoising_Decoder()
    # res= model(a)
    # print(model.embed.weight)
    # d_res,hidden_res = model1(res,res)
    # print(d_res.shape)
    # print(hidden_res.shape)
    encoder_optimizer = optim.Adam(model.parameters(), lr=0.001)
    decoder_optimizer = optim.Adam(model1.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    # # label=torch.tensor([2], dtype=torch.int64)
    # # loss=criterion(d_res,label)
    # # print(loss)
    # 加载字典
    word2id = np.load('word2id.npy', allow_pickle=True).item()
    id2word = np.load('id2word.npy', allow_pickle=True).item()
    # print(train[0].tolist())
    with open('train_corpus','r') as f:
        data = f.readlines()
    train_data=[]
    train_label=[]
    for i in range(len(data)-1):
        pre_train=[]
        pre_label=[]
        for item in data[i].strip().split(' '):
            pre_train.append(word2id[item])
        for item in data[i+1].strip().split(' '):
            pre_label.append(word2id[item])
        pre_train_tensor=torch.Tensor(pre_train)
        pre_label_tensor=torch.Tensor(pre_label)
        train_data.append(pre_train_tensor.unsqueeze(0))
        train_label.append(pre_label_tensor.unsqueeze(1))
    print(len(train_data))
    # print(len(train_label))

    # for epoch in range(121):
    #     start = time.time()
    #     epoch_avg_loss=0
    #     for i in range(len(train_data)):
    #         input_tensor= train_data[i].long()
    #         label_avg_loss=0
    #         encoder_optimizer.zero_grad()
    #         encoder_outputs=model(input_tensor)
    #         encoder_hidden=encoder_outputs
    #         pre_len=len(train_label[i])
    #         for j in range(len(train_label[i])):
    #             # print("present encoder hidden:",encoder_hidden)
    #             decoder_optimizer.zero_grad()
    #             res,hidden = model1(encoder_outputs, encoder_hidden)
    #             # print("decoder output shape:",decoder_outputs.shape)
    #             # print("decoder hidden shape:",decoder_hidden.shape)
    #             # print("present attention weight shape:",pre_attn_weight.shape)
    #             encoder_hidden = hidden
    #             loss = criterion(res,train_label[i][j].long())
    #             # loss.backward()
    #             # print("label batch ",j," loss:",loss)
    #             label_avg_loss+=loss
    #             # print("after decode hidden:",encoder_hidden)
    #             # break
    #         label_avg_loss/=pre_len
    #         # print("batch:",i," loss:",label_avg_loss)
    #         epoch_avg_loss+=label_avg_loss
    #         label_avg_loss.backward()
    #         encoder_optimizer.step()
    #         decoder_optimizer.step()
    #         # label_avg_loss.backward()
    #         # break
    #     epoch_avg_loss/=2320
    #     end = time.time()
    #     pre_msg=msg_package(epoch,start,end,epoch_avg_loss)
    #     logger.info("%s",pre_msg)
        # print("epoch:",epoch,"loss:",epoch_avg_loss.detach().numpy()," time:",end-start,"s")
        # break
        # if epoch_avg_loss<0.9:
        #     pre_enc_model="enc_epoch"+str(epoch)+".pth"
        #     pre_dec_model="dec_epoch"+str(epoch)+".pth"
        #     torch.save(model,pre_enc_model)
        #     torch.save(model1,pre_dec_model)
        #     break
    # torch.save(model,"encoder0.2epoch121.pth")
    # torch.save(model1,"decoder0.2epoch121.pth")

    encoder_dict = torch.load('./epoch121_0.4/encoder0.4epoch121.pth')
    decoder_dict = torch.load('./epoch121_0.4/decoder0.4epoch121.pth')
    sentence=["<sos> But as the riper should by time decease, <eos>","<sos> But thou, contracted to thine own bright eyes, <eos>","<sos> Making a famine where abundance lies, <eos>","<sos> Thou that art now the world's fresh ornament <eos>","<sos> Within thine own bud buriest thy content <eos>","<sos> Pity the world, or else this glutton be, <eos>"]
    test=["<sos> His tender heir might bear his memory: <eos>","<sos> Feed'st thy light'st flame with self-substantial fuel, <eos>","<sos> Thyself thy foe, to thy sweet self too cruel. <eos>","<sos> And only herald to the gaudy spring, <eos>","<sos> And, tender churl, makest waste in niggarding. <eos>","<sos> To eat the world's due, by the grave and thee. <eos>"]
    
    sen_id=[]
    test_id=[]
    for i in range(len(sentence)):
        pre_id=[]
        for item in sentence[i].split(' '):
            pre_id.append(word2id[item])
        pre_tensor = torch.LongTensor(pre_id).unsqueeze(0)
        sen_id.append(pre_tensor)

    # print(sen_id)
    for i in range(len(test)):
        pre_id=[]
        for item in test[i].split(' '):
            pre_id.append(word2id[item])
        test_id.append(pre_id)
    # print(sen_id)
    # print(test_id)

    res_list=[]
    count_res=[]
    for i in range(len(sen_id)):
        pre_tensor=sen_id[i]
        encoder_outputs=encoder_dict(pre_tensor)
        encoder_hidden=encoder_outputs
        res_lis=[]
        for j in range(len(test_id[i])):
            res,hidden = decoder_dict(encoder_outputs, encoder_hidden)
            encoder_hidden = hidden
            # print(hidden.shape)
            # count_res.append(res.detach().numpy().tolist())
            res_lis.append(torch.argmax(res).detach().numpy().tolist())
            # break
        res_list.append(res_lis)
        # print(res_lis)
        # print(test_id[i])
        # print('====')
    count=0
    total=0
    pre_tru=np.zeros((59,2))
    for i in range(len(sen_id)):
        for j in range(len(test_id[i])):
            # print(res_list[i][j],end=' ')
            # print(test_id[i][j])
            pre_tru[count][0]=res_list[i][j]
            pre_tru[count][1]=test_id[i][j]
            count+=1
    # print(pre_tru)
    np.save('pre_tru.npy',pre_tru)

            # total+=1
            # if test_id[i][j]==res_list[i][j]:
            #     count+=1
    # print(count)
    # print(total)
    # print(len(count_res))
    # print(len(count_res[0][0]))
    # np_count_res=np.array(count_res).squeeze()
    # np.save("res.npy",np_count_res)
    # np_count_res=np.load('res.npy')
    # print(np_count_res.shape)
    # with open("res.txt",'a') as f:
    #     for i in range(len(count_res)):
    #         for j in range(len(count_res[i])):
    #             for item in count_res[i][j]:
    #                 f.write(str(item))
    #                 f.write(' ')
    #             f.write('\n')