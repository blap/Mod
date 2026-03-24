import sys  
c=open('src/inference_pio/plugins/flash_attention/flash_attention_backward_wrapper.py','r',encoding='utf-8').read()  
start=c.find('class FlashAttentionBackward:')  
end=c.find('# =====', 23000)  
sys.stderr.write('start=%d end=%d\n' % (start, end))  
new_class = '''class FlashAttentionBackward:  
    def backward(self, Q, K, V, O, dO, causal=False):  
        if hasattr(Q, 'shape'):  
            batch_size, num_heads, seq_len, head_dim = Q.shape  
            Q_flat, K_flat, V_flat, O_flat, dO_flat = Q.flatten().tolist(), K.flatten().tolist(), V.flatten().tolist(), O.flatten().tolist(), dO.flatten().tolist()  
        else:  
            batch_size, num_heads, seq_len, head_dim = 1, 8, len(Q)//512, 64  
            Q_flat, K_flat, V_flat, O_flat, dO_flat = Q, K, V, O, dO  
        dq_list, dk_list, dv_list = flash_attention_backward(Q_flat, K_flat, V_flat, O_flat, dO_flat, batch_size, num_heads, seq_len, head_dim, causal, 'auto', True)  
        return np.array(dq_list,dtype=np.float32).reshape(batch_size,num_heads,seq_len,head_dim), np.array(dk_list,dtype=np.float32).reshape(batch_size,num_heads,seq_len,head_dim), np.array(dv_list,dtype=np.float32).reshape(batch_size,num_heads,seq_len,head_dim)  
    def backward_and_recompute(self, Q, K, V, O, dO, causal=False): return self.backward(Q, K, V, O, dO, causal)  
'''  
c = c[:start] + new_class + c[end:]  
open('src/inference_pio/plugins/flash_attention/flash_attention_backward_wrapper.py','w',encoding='utf-8').write(c)  
sys.stderr.write('Done, new size=%d\n' % len(c)) 
